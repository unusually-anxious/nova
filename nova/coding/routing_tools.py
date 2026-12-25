"""Model-routing tools through the v1.1.1 tool boundary (Phase 6).

Risk mapping: ``model_route_explain`` (blueprint ``model.route.explain``; registry names are dot-free) / ``model_route_stats`` are
``low`` reads; recording a graded outcome is ``medium`` (the ledger
itself refuses self-grading); setting a human pin is ``sensitive``
(always step-up) and only ever *records* the pin request -- pins are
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
            job_id=str(args.get("job_id") or ""),
            project_id=str(args.get("project_id") or "default"),
            risk=str(args.get("risk") or "normal"),
            privacy_class=str(args.get("privacy_class") or "standard"),
            require_structured=bool(args.get("require_structured")))
        return {"decision": decision.to_dict(),
                "explanation": decision.explain()}

    def record_outcome(self, **args: Any) -> dict:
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
                 tools.record_outcome, risk_class="medium",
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
                      "success", "grader", "evidence_ref"])),
        ToolSpec("model_pin",
                 "Request a human model pin (Kai applies in config)",
                 tools.request_pin, risk_class="sensitive",
                 input_schema=_schema({"scope": _STR, "model": _STR},
                                      ["scope", "model"])),
    ]
    for spec in specs:
        registry.register(spec)
        registry.set_permission(spec.name, True)
    return tools


__all__ = ["RoutingTools", "register_routing_tools", "RoutingError"]
