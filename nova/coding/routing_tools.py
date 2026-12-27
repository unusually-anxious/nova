"""Model-routing tools through the v1.1.1 tool boundary (Phase 6).

Risk mapping: ``model_route_explain`` (blueprint ``model.route.explain``; registry names are dot-free) / ``model_route_stats`` are
``low`` reads; recording a graded outcome is ``sensitive`` (always
step-up approval: the agent must never grade its own work, and a
grader string alone proves nothing); setting a human pin is
``sensitive`` (always step-up) and only ever *records* the pin request -- pins are
config, applied by Kai, never silently by the agent.
"""
from __future__ import annotations

from typing import Any, Optional

from nova.coding.routing import (
    AdaptiveRouter, Outcome, PerformanceLedger, RoutingError)
from nova.compute.evidence import redact_secrets
from nova.core.tools import ToolRegistry, ToolSpec


def _schema(properties: Optional[dict] = None,
            required: Optional[list] = None) -> dict:
    schema: dict = {"type": "object", "properties": properties or {},
                    "additionalProperties": False}
    if required:
        schema["required"] = required
    return schema


_STR = {"type": "string", "minLength": 1, "maxLength": 512}
_NUM = {"type": "number", "minimum": 0}
_INT = {"type": "integer", "minimum": 0}


class RoutingTools:
    """Handlers bound to one AdaptiveRouter + its ledger."""

    def __init__(self, router: AdaptiveRouter) -> None:
        self.router = router
        self.ledger: PerformanceLedger = router.ledger

    def explain(self, **args: Any) -> dict:
        text = self.router.explain(str(args["decision_id"]))
        return {"explanation": redact_secrets(text)}

    def stats(self, **args: Any) -> dict:
        return self.router.stats_report()

    def decide(self, **args: Any) -> dict:
        decision = self.router.decide(
            task_type=args.get("task_type"),
            task_text=str(args.get("task_text") or ""),
            job_id=str(args.get("job_id") or decision.get("job_id") or ""),
            project_id=str(args.get("project_id") or "default"),
            risk=str(args.get("risk") or "normal"),
            privacy_class=str(args.get("privacy_class") or "standard"),
            require_structured=bool(args.get("require_structured")))
        return {"decision": decision.to_dict(),
                "explanation": decision.explain()}

    def record_outcome(self, **args: Any) -> dict:
        # Anti-self-grading (defense in depth behind the sensitive
        # risk class): an outcome must reference a real routing
        # decision in the ledger, match that decision's task type and
        # chosen/would-choose model, carry evidence referencing the
        # decision or its job, and not duplicate an outcome already
        # recorded for that decision+model.  A fabricated
        # grader="verifier" with invented evidence is refused.
        decision_id = str(args.get("decision_id") or "")
        if not decision_id:
            raise RoutingError(
                "outcome refused: decision_id is required (outcomes "
                "must be graded against a recorded routing decision, "
                "never self-graded)")
        decision = self.ledger.decision(decision_id)
        if decision is None:
            raise RoutingError(
                f"outcome refused: unknown decision_id {decision_id!r} "
                "(no such recorded routing decision)")
        if str(args.get("task_type") or "") != decision.get("task_type"):
            raise RoutingError(
                "outcome refused: task_type does not match the "
                "recorded decision")
        models = {(decision.get("chosen_provider"),
                   decision.get("chosen_model")),
                  (decision.get("would_provider"),
                   decision.get("would_model"))}
        if (str(args.get("provider") or ""),
                str(args.get("model") or "")) not in models:
            raise RoutingError(
                "outcome refused: provider/model was neither chosen "
                "nor would-choose for the recorded decision")
        job_id = str(args.get("job_id") or "")
        if job_id and decision.get("job_id") and \
                job_id != decision.get("job_id"):
            raise RoutingError(
                "outcome refused: job_id does not match the recorded "
                "decision")
        evidence_ref = str(args.get("evidence_ref") or "")
        anchors = [decision_id, str(decision.get("job_id") or "")]
        if not any(a and a in evidence_ref for a in anchors):
            raise RoutingError(
                "outcome refused: evidence_ref must reference the "
                "decision_id or its job_id")
        for prior in self.ledger.outcomes(
                provider=str(args.get("provider") or ""),
                model=str(args.get("model") or "")):
            if prior.get("decision_id") == decision_id:
                raise RoutingError(
                    "outcome refused: an outcome is already recorded "
                    "for this decision and model (duplicate grading)")
        outcome = Outcome(
            provider=str(args["provider"]), model=str(args["model"]),
            version=str(args["version"]), task_type=str(args["task_type"]),
            success=bool(args["success"]), grader=str(args["grader"]),
            evidence_ref=str(args["evidence_ref"]),
            job_id=str(args.get("job_id") or ""),
            tokens=int(args.get("tokens") or 0),
            cost_usd=float(args.get("cost_usd") or 0.0),
            latency_seconds=float(args.get("latency_seconds") or 0.0),
            difficulty=float(args.get("difficulty", 0.5)),
            decision_id=str(args.get("decision_id") or ""))
        row = self.ledger.record_outcome(outcome)
        return {"recorded": row["id"], "seq": row["seq"]}

    def request_pin(self, **args: Any) -> dict:
        # Sensitive: step-up gated by the registry.  Records intent in
        # the decision log; config application remains Kai's action.
        return {"pin_request": {"scope": str(args["scope"]),
                                "model": str(args["model"]),
                                "status": "awaiting_kai_config"},
                "note": "pins are config; apply in model-routing config "
                        "to take effect"}


def register_routing_tools(registry: ToolRegistry,
                           router: AdaptiveRouter) -> RoutingTools:
    tools = RoutingTools(router)
    specs = [
        ToolSpec("model_route_explain",
                 "Explain a routing decision from ledger evidence",
                 tools.explain, risk_class="low", idempotent=True,
                 input_schema=_schema({"decision_id": _STR},
                                      ["decision_id"])),
        ToolSpec("model_route_stats",
                 "Per-model/task-type performance + calibration report",
                 tools.stats, risk_class="low", idempotent=True,
                 input_schema=_schema()),
        ToolSpec("model_route_decide",
                 "Route a task (shadow by default; decision recorded)",
                 tools.decide, risk_class="medium",
                 input_schema=_schema({
                     "task_type": _STR, "task_text": _STR, "job_id": _STR,
                     "project_id": _STR, "risk": _STR,
                     "privacy_class": _STR,
                     "require_structured": {"type": "boolean"}})),
        ToolSpec("model_route_record_outcome",
                 "Record a graded outcome (self-grading refused)",
                 tools.record_outcome, risk_class="sensitive",
                 input_schema=_schema({
                     "provider": _STR, "model": _STR, "version": _STR,
                     "task_type": _STR, "success": {"type": "boolean"},
                     "grader": _STR, "evidence_ref": _STR,
                     "job_id": _STR, "tokens": _INT, "cost_usd": _NUM,
                     "latency_seconds": _NUM,
                     "difficulty": {"type": "number", "minimum": 0,
                                    "maximum": 1},
                     "decision_id": _STR},
                     ["provider", "model", "version", "task_type",
                      "success", "grader", "evidence_ref",
                      "decision_id"])),
        ToolSpec("model_pin",
                 "Request a human model pin (operator applies in config)",
                 tools.request_pin, risk_class="sensitive",
                 input_schema=_schema({"scope": _STR, "model": _STR},
                                      ["scope", "model"])),
    ]
    for spec in specs:
        registry.register(spec)
        # Seed permission ONLY when no row exists: an explicit user
        # disable must survive restarts/re-registration.
        row = registry.db.query_one(
            "SELECT allowed FROM tool_permissions WHERE tool_name = ?",
            (spec.name,))
        if row is None:
            registry.set_permission(spec.name, True)
    return tools


__all__ = ["RoutingTools", "register_routing_tools", "RoutingError"]
