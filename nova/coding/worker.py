"""Production wiring for coding jobs (v1.3 F-B2, with F-B5/F-B6).

One factory builds the loop every production entry point executes
with -- operator CLI (``job_cli``), claiming worker (``run-next``),
and the developer dashboard's step-up-gated worker route -- so the
Phase 5/6 subsystems are actually injected instead of existing only
in tests:

- adaptive router over a persistent performance ledger
  (``routing_ledger.db``), **shadow mode by default**; active routing
  only when the operator's ``config/model-routing.json`` explicitly
  opts a task type in (never forced here);
- per-job challenge reviewer (bound to the job's workspace, budget
  scaled by the job's risk), spending from the same budgeted model
  client as the loop;
- developer memory (``dev_memory.db``): lesson retrieval at planning
  time and a quarantined postmortem draft on failure;
- the shared core/stop DB (``core_db_path``) so a dashboard emergency
  stop halts CLI/worker jobs, fail-closed when unreadable (F-B6);
- claiming execution (F-B5): ``run_next`` atomically claims under a
  lease/heartbeat, so dashboard-queued jobs are executed exactly once
  however many workers race.

Paths align with the dashboard's ``DevPaths`` convention:
``<data>/coding-jobs/jobs.db``, ``<data>/dev_memory.db``,
``<data>/routing_ledger.db``, core DB ``<data>/nova.db`` unless the
operator configures another.  The CLI's ``--state-dir`` is the
``coding-jobs`` directory; its parent is the data dir, so a CLI
worker and the dashboard share queue, ledger, memory, and stop DB.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from nova.coding.jobs import Job, JobStore
from nova.coding.loop import CodingLoop
from nova.coding.model_client import JobBudget, StructuredModelClient
from nova.coding.policy import ApprovalPolicy

__all__ = [
    "ProductionPaths",
    "paths_for_state_dir",
    "paths_for_data_dir",
    "load_routing_config",
    "load_approval_policy",
    "ensure_stop_db",
    "scripted_router",
    "real_router",
    "build_production_loop",
    "ProductionLoop",
]

_ROLES = ("planning", "coding", "debugging", "review",
          "structured", "generation", "reasoning")
_RISK_TO_CHALLENGE = {"low": "low", "normal": "medium",
                      "high": "high", "sensitive": "critical"}


@dataclass(frozen=True)
class ProductionPaths:
    """Shared store locations for one NOVA data dir."""

    data_dir: Path
    coding_state: Path          # <data>/coding-jobs (CLI --state-dir)
    jobs_db: Path
    state_root: Path            # per-job registry/verification state
    dev_memory_db: Path
    ledger_db: Path
    core_db: Path               # shared emergency-stop DB

    @classmethod
    def from_data_dir(cls, data_dir: str | Path,
                      core_db: str | Path | None = None
                      ) -> "ProductionPaths":
        data = Path(data_dir)
        coding = data / "coding-jobs"
        return cls(
            data_dir=data, coding_state=coding,
            jobs_db=coding / "jobs.db", state_root=coding / "jobs",
            dev_memory_db=data / "dev_memory.db",
            ledger_db=data / "routing_ledger.db",
            core_db=Path(core_db) if core_db else data / "nova.db")


def paths_for_data_dir(data_dir: str | Path,
                       core_db: str | Path | None = None
                       ) -> ProductionPaths:
    return ProductionPaths.from_data_dir(data_dir, core_db=core_db)


def paths_for_state_dir(state_dir: str | Path,
                        core_db: str | Path | None = None,
                        dev_memory_db: str | Path | None = None,
                        ledger_db: str | Path | None = None
                        ) -> ProductionPaths:
    """CLI ``--state-dir`` (= ``<data>/coding-jobs``) -> shared paths.

    The parent of the state dir is the data dir, matching the
    dashboard layout exactly; explicit overrides win."""
    state = Path(state_dir)
    paths = ProductionPaths.from_data_dir(state.parent, core_db=core_db)
    # Honour a state dir that is not literally <data>/coding-jobs for
    # the queue itself, while memory/ledger/stop stay shared.
    return ProductionPaths(
        data_dir=paths.data_dir, coding_state=state,
        jobs_db=state / "jobs.db", state_root=state / "jobs",
        dev_memory_db=(Path(dev_memory_db) if dev_memory_db
                       else paths.dev_memory_db),
        ledger_db=Path(ledger_db) if ledger_db else paths.ledger_db,
        core_db=paths.core_db)


def _load_config_json(name: str,
                      config_dir: str | Path | None) -> Optional[dict]:
    """Operator config file dict, or None when absent.

    A present-but-invalid file raises: production wiring fails
    closed rather than silently falling back to defaults the
    operator did not choose."""
    base = Path(config_dir) if config_dir else Path("config")
    path = base / name
    if path.is_symlink():
        # Operator policy (trusted projects / routing) must be a real
        # file in the config dir, not a link an agent-writable tree
        # can point at attacker-chosen JSON.
        raise ValueError("%s must not be a symlink" % path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("%s must contain a JSON object" % path)
    return data


def load_routing_config(config_dir: str | Path | None = None) -> Any:
    """Routing policy: operator file if present, else shadow defaults
    with the Phase 6 cost envelopes.  Shadow is retained unless the
    operator file explicitly selects active task types."""
    from nova.coding.routing import RoutingConfig
    data = _load_config_json("model-routing.json", config_dir)
    if data is not None:
        return RoutingConfig.from_dict(data)
    return RoutingConfig(max_cost_per_job_usd=1.0,
                         max_cost_per_day_usd=5.0,
                         max_cost_per_month_usd=50.0,
                         exploration_budget_usd=2.0)


def load_approval_policy(config_dir: str | Path | None = None
                         ) -> ApprovalPolicy:
    """Kai-approved policy; trusted projects only from the operator's
    human-maintained ``config/coding-loop.json`` allowlist."""
    data = _load_config_json("coding-loop.json", config_dir)
    trusted: tuple = ()
    if data is not None:
        policy = data.get("approval_policy") or {}
        if not isinstance(policy, dict):
            raise ValueError("approval_policy must be a JSON object")
        projects = policy.get("trusted_projects") or []
        if isinstance(projects, (str, bytes)) or not isinstance(
                projects, (list, tuple)):
            # A bare string iterated per-character, silently trusting
            # one-letter project ids ("nova" -> n/o/v/a).
            raise ValueError(
                "trusted_projects must be a list of project ids")
        trusted = tuple(str(p) for p in projects if isinstance(p, str))
    return ApprovalPolicy(trusted_projects=trusted)


def ensure_stop_db(core_db: Path) -> Path:
    """Create the shared stop DB (full core schema) when absent.

    An existing file is left untouched: if it is corrupt/unreadable
    the loop's fail-closed stop check treats jobs as stopped rather
    than this factory silently replacing the operator's DB."""
    core_db = Path(core_db)
    if not core_db.is_file():
        from nova.db import Database
        core_db.parent.mkdir(parents=True, exist_ok=True)
        Database(str(core_db)).close()
    return core_db


def scripted_router(replies: list) -> Any:
    """Offline scripted backend router (CLI ``--scripted``)."""
    from nova.core.inference_backend import (
        FakeInferenceBackend, InferenceRouter, ModelAssignment)
    backend = FakeInferenceBackend(
        replies=[str(r) for r in replies], default_reply=None)
    router = InferenceRouter()
    router.add_backend(backend)
    for role in _ROLES:
        router.assign(ModelAssignment(role=role, provider="fake",
                                      model="fake-model"))
    return router


def real_router(model_manager: Any, config: Any) -> Any:
    """Configured ModelManager backend router.

    Role mapping follows config/docs/MODEL_BEHAVIOR.md (and
    eval_live's live-verified routing): reasoning/review on
    ``reasoning_model`` (GLM, generous max_tokens), structured and
    coding roles on ``structured_model`` (DeepSeek, clean JSON).
    The previous primary-for-reasoning / fallback-for-everything-else
    mapping inverted both once primary/fallback swapped defaults."""
    from nova.core.inference_backend import (
        InferenceRouter, ModelAssignment, ModelManagerBackend)
    router = InferenceRouter()
    router.add_backend(ModelManagerBackend(model_manager))
    reasoning = getattr(config, "reasoning_model", None) \
        or config.fallback_model
    structured = getattr(config, "structured_model", None) \
        or config.primary_model
    for role in _ROLES:
        model = reasoning if role in ("reasoning", "review") else structured
        router.assign(ModelAssignment(role=role,
                                      provider="model-manager",
                                      model=model))
    return router


def _scripted_candidates() -> list:
    """Routing candidates for scripted mode: the fake model is a
    declared local candidate so shadow decisions/outcomes record its
    real identity instead of 'unknown'."""
    from nova.coding.routing import ModelCandidate, default_candidates
    return [ModelCandidate(
        provider="fake", model="fake-model", version="scripted",
        location="local", structured_reliable=True,
        est_cost_per_call_usd=0.0, est_latency_seconds=0.0,
        capabilities={"scripted": True})] + default_candidates()


class ProductionLoop:
    """A wired CodingLoop plus the stores it owns (close together)."""

    def __init__(self, loop: CodingLoop, closables: list,
                 paths: ProductionPaths) -> None:
        self.loop = loop
        self.paths = paths
        self._closables = closables

    async def run(self, job_id: str) -> Job:
        return await self.loop.run(job_id)

    async def run_next(self) -> Optional[Job]:
        return await self.loop.run_next()

    async def approve(self, job_id: str) -> Job:
        return await self.loop.approve(job_id)

    def close(self) -> None:
        for item in reversed(self._closables):
            try:
                item.close()
            except Exception:  # noqa: BLE001 -- close is best-effort
                pass

    def __enter__(self) -> "ProductionLoop":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def build_production_loop(
        paths: ProductionPaths,
        model_client: StructuredModelClient,
        *,
        scripted: bool = False,
        policy: Optional[ApprovalPolicy] = None,
        routing_config: Any = None,
        config_dir: str | Path | None = None,
        store: Optional[JobStore] = None,
        lease_seconds: Optional[float] = None) -> ProductionLoop:
    """Build the production loop with router/challenge/dev-memory/
    stop all injected (F-B2).  ``model_client`` is built by the
    caller (scripted, ModelManager, or dashboard core manager) so
    each job gets a fresh budget ledger while backends may be shared.
    """
    from nova.coding.challenge import ChallengeReviewer, budget_for_risk
    from nova.coding.dev_memory import DeveloperMemoryStore
    from nova.coding.routing import PerformanceLedger, default_candidates

    paths.coding_state.mkdir(parents=True, exist_ok=True)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    ensure_stop_db(paths.core_db)
    own_store = store is None
    job_store = store or JobStore(paths.jobs_db)
    ledger = PerformanceLedger(paths.ledger_db)
    dev_memory = DeveloperMemoryStore(paths.dev_memory_db)
    closables: list = [ledger, dev_memory]
    if own_store:
        closables.append(job_store)

    def challenge_factory(job: Job, checkpoint: dict) -> Any:
        risk = _RISK_TO_CHALLENGE.get(
            str(checkpoint.get("risk") or "normal"), "medium")
        return ChallengeReviewer(
            job.workspace_root, model_client=model_client,
            budget=budget_for_risk(risk))

    kwargs: dict = {}
    if lease_seconds is not None:
        kwargs["lease_seconds"] = lease_seconds
    loop = CodingLoop(
        job_store, model_client,
        policy=policy or load_approval_policy(config_dir),
        state_root=paths.state_root,
        challenge_reviewer_factory=challenge_factory,
        dev_memory=dev_memory,
        performance_ledger=ledger,
        routing_config=routing_config or load_routing_config(config_dir),
        routing_candidates=(_scripted_candidates() if scripted
                            else default_candidates()),
        core_db_path=paths.core_db,
        **kwargs)
    return ProductionLoop(loop, closables, paths)


def fresh_client(router: Any, budget: Optional[JobBudget] = None
                 ) -> StructuredModelClient:
    """Fresh per-job budgeted client over a (possibly shared) router."""
    return StructuredModelClient(router, budget=budget or JobBudget())
