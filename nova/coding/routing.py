"""Adaptive model orchestration (v1.2 Phase 6, blueprint 7.1).

Routing starts from config defaults and earns its way to adaptation.
Nothing here assumes a model is best at anything: a performance ledger
records graded outcomes per model (version-pinned) x task type, and the
router selects by confidence-aware, cost-adjusted evidence only after a
minimum sample, with capped exploration, human pins, budget envelopes,
drift quarantine, and an auditable decision record for every choice.

Hard rules, enforced in code (not prompts):

- **No self-grading.**  Outcomes are accepted only from deterministic
  tests, the independent verifier, benchmark grading, or the user.
  ``grader="model"`` / ``"agent"`` / ``"self"`` is rejected.
- **Cold start is honest.**  Below ``min_samples`` graded outcomes in a
  cell there is no adaptation for that cell -- config defaults decide.
- **Shadow first.**  Default mode is ``shadow``: the router logs what
  it *would* choose while fixed/pinned routing executes.  Active
  routing is opt-in per task type.
- **Pins beat policy, never hard constraints.**  A human pin beats
  adaptive selection and exploration, but privacy class, forbidden
  models, quarantine, and budget envelopes still refuse.
- **Exploration is capped and labelled.**  Default <=10% of eligible
  decisions, never on sensitive/high-risk work or never-explore task
  types, and the cap is enforced against the decision log itself.
- **Append-only ledger.**  Outcomes and decisions are hash-chained;
  UPDATE/DELETE are blocked by triggers.  Tampering breaks the chain
  and ``verify_chain()`` says so.
- **Version change resets trust.**  Stats are computed per model
  version; a new version starts at cold start while prior rows remain
  queryable.  A sudden outcome drop quarantines the model from
  autonomous routing pending re-evaluation.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from nova.compute.policy import (
    Candidate as ComputeCandidate, JobRequirements, PlacementPolicy,
    select_backend)
from nova.compute.types import BackendKind, IsolationTier
from nova.core.inference_backend import InferenceBackend, InferenceUnavailable

TASK_TYPES = ("planning", "coding", "debugging", "review",
              "structured", "lightweight")
# Roles used by the Phase 3 loop map onto task types for ledger cells.
ROLE_TO_TASK_TYPE = {
    "planning": "planning", "coding": "coding", "debugging": "debugging",
    "review": "review", "structured": "structured",
    "generation": "lightweight", "reasoning": "planning",
    "triage": "lightweight", "routing": "lightweight",
}
GRADERS = ("tests", "verifier", "benchmark", "user")
PRIVACY_RANK = {"standard": 0, "internal": 1, "personal": 2,
                "secrets_adjacent": 3, "local_only": 4}
# Cold-start defaults (documented, live-evidence based): structured
# output -> DeepSeek (GLM reasoning overhead truncates JSON at small
# max_tokens, verified 2026-12-25); reasoning/planning -> GLM.
COLD_START_DEFAULTS = {
    "planning": "GLM-5.3-Flash",
    "coding": "DeepSeek-V4.1-Flash",
    "debugging": "DeepSeek-V4.1-Flash",
    "review": "DeepSeek-V4.1-Flash",
    "structured": "DeepSeek-V4.1-Flash",
    "lightweight": "DeepSeek-V4.1-Flash",
}
DEFAULT_PROVIDER = "amd-tokenlab"


class RoutingError(RuntimeError):
    """Routing refused or misconfigured (fail closed, never guess)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
        default=str).encode("utf-8")).hexdigest()


def _check_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RoutingError(f"{name} must be a non-empty string")
    return value.strip()


def _check_nonneg(name: str, value: Any) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise RoutingError(f"{name} must be a finite number >= 0")
    return float(value)


def classify_task(text: str = "", *, hint: Optional[str] = None,
                  role: Optional[str] = None) -> str:
    """Deterministic task-type classification (hint/role win)."""
    if hint is not None:
        if hint not in TASK_TYPES:
            raise RoutingError(f"unknown task type hint {hint!r}")
        return hint
    if role is not None and role in ROLE_TO_TASK_TYPE:
        return ROLE_TO_TASK_TYPE[role]
    lowered = f" {str(text).lower()} "
    rules = (
        ("debugging", ("debug", "failing test", "fix the bug", "traceback",
                       "root cause", "regression")),
        ("review", ("review", "audit", "security check", "challenge")),
        ("planning", ("plan", "architect", "design", "roadmap", "propose")),
        ("structured", ("json", "schema", "extract", "classify", "parse")),
        ("lightweight", ("summar", "triage", "rename", "typo", "format")),
        ("coding", ("implement", "write", "build", "refactor", "feature",
                    "add ", "create")),
    )
    for task_type, needles in rules:
        if any(n in lowered for n in needles):
            return task_type
    return "coding"


@dataclass(frozen=True)
class ModelCandidate:
    """One routable model with declared capabilities (never assumed)."""
    provider: str
    model: str
    version: str = "unknown"
    location: str = "cloud"            # local | cloud
    max_privacy: str = "internal"      # highest privacy class it may see
    structured_reliable: bool = False
    context_tokens: int = 0
    est_cost_per_call_usd: float = 0.0
    est_latency_seconds: float = 0.0
    capabilities: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_str("provider", self.provider)
        _check_str("model", self.model)
        if self.location not in ("local", "cloud"):
            raise RoutingError("location must be 'local' or 'cloud'")
        if self.max_privacy not in PRIVACY_RANK:
            raise RoutingError(f"unknown privacy class {self.max_privacy!r}")
        _check_nonneg("est_cost_per_call_usd", self.est_cost_per_call_usd)
        _check_nonneg("est_latency_seconds", self.est_latency_seconds)
        if self.location == "local":
            # Local inference never leaves the machine.
            object.__setattr__(self, "max_privacy", "local_only")

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.model}@{self.version}"

    def privacy_ok(self, privacy_class: str) -> bool:
        if privacy_class not in PRIVACY_RANK:
            raise RoutingError(f"unknown privacy class {privacy_class!r}")
        return PRIVACY_RANK[privacy_class] <= PRIVACY_RANK[self.max_privacy]

    def to_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model,
                "version": self.version, "location": self.location,
                "max_privacy": self.max_privacy,
                "structured_reliable": self.structured_reliable,
                "context_tokens": self.context_tokens,
                "est_cost_per_call_usd": self.est_cost_per_call_usd,
                "est_latency_seconds": self.est_latency_seconds,
                "capabilities": dict(self.capabilities)}


def default_candidates() -> list:
    """TokenLab pair + local stub, capabilities as live-observed."""
    return [
        ModelCandidate(
            provider=DEFAULT_PROVIDER, model="DeepSeek-V4.1-Flash",
            version="tokenlab-2026-12", location="cloud",
            max_privacy="internal", structured_reliable=True,
            context_tokens=1048576, est_cost_per_call_usd=0.001,
            est_latency_seconds=2.0,
            capabilities={"json_mode": True, "reasoning_overhead": "none",
                          "note": "structured default; live-verified"}),
        ModelCandidate(
            provider=DEFAULT_PROVIDER, model="GLM-5.3-Flash",
            version="tokenlab-2026-12", location="cloud",
            max_privacy="internal", structured_reliable=False,
            context_tokens=0, est_cost_per_call_usd=0.001,
            est_latency_seconds=6.0,
            capabilities={"json_mode": True,
                          "reasoning_overhead": "49-472 tokens/call",
                          "note": "reasoning default; truncates JSON at "
                                  "small max_tokens (live-verified)"}),
        ModelCandidate(
            provider="local", model="local-stub", version="stub",
            location="local", structured_reliable=False,
            est_cost_per_call_usd=0.0, est_latency_seconds=0.0,
            capabilities={"stub": True,
                          "note": "Ollama-style adapter; no real local "
                                  "model configured"}),
    ]


@dataclass(frozen=True)
class RoutingConfig:
    """Adaptive routing policy.  Shadow ON, active opt-in (blueprint)."""
    mode: str = "shadow"                       # shadow | active | off
    active_task_types: frozenset = frozenset()
    min_samples: int = 20
    exploration_cap: float = 0.10
    never_explore_task_types: frozenset = frozenset({"review"})
    objective: str = "success_per_usd"         # or "success"
    prior_strength: float = 10.0               # shrinkage pseudo-count
    cold_start: Mapping[str, str] = field(
        default_factory=lambda: dict(COLD_START_DEFAULTS))
    pins: Mapping[str, str] = field(default_factory=dict)      # task/project -> model
    forbidden: frozenset = frozenset()         # model names or provider/model
    max_cost_per_job_usd: Optional[float] = None
    max_cost_per_day_usd: Optional[float] = None
    max_cost_per_month_usd: Optional[float] = None
    exploration_budget_usd: Optional[float] = None
    drift_window: int = 10
    drift_drop: float = 0.4

    def __post_init__(self) -> None:
        if self.mode not in ("shadow", "active", "off"):
            raise RoutingError("mode must be shadow|active|off")
        bad = set(self.active_task_types) - set(TASK_TYPES)
        if bad:
            raise RoutingError(f"unknown active task types {sorted(bad)}")
        bad = set(self.never_explore_task_types) - set(TASK_TYPES)
        if bad:
            raise RoutingError(f"unknown never-explore types {sorted(bad)}")
        if (isinstance(self.min_samples, bool)
                or not isinstance(self.min_samples, int)
                or self.min_samples < 1):
            raise RoutingError("min_samples must be a positive int")
        if not (0.0 <= self.exploration_cap <= 0.5):
            raise RoutingError("exploration_cap must be within [0, 0.5]")
        if self.objective not in ("success_per_usd", "success"):
            raise RoutingError("objective must be success_per_usd|success")
        if self.prior_strength <= 0:
            raise RoutingError("prior_strength must be > 0")
        for name in ("max_cost_per_job_usd", "max_cost_per_day_usd",
                     "max_cost_per_month_usd", "exploration_budget_usd"):
            value = getattr(self, name)
            if value is not None:
                _check_nonneg(name, value)
        for task_type in self.cold_start:
            if task_type not in TASK_TYPES:
                raise RoutingError(f"cold_start key {task_type!r} not a task type")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RoutingConfig":
        if not isinstance(data, Mapping):
            raise RoutingError("routing config must be an object")
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - allowed - {"_comment"}
        if unknown:
            raise RoutingError(f"unknown routing config keys {sorted(unknown)}")
        kwargs = {k: v for k, v in data.items() if k in allowed}
        for key in ("active_task_types", "never_explore_task_types",
                    "forbidden"):
            if key in kwargs:
                kwargs[key] = frozenset(kwargs[key])
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return {"mode": self.mode,
                "active_task_types": sorted(self.active_task_types),
                "min_samples": self.min_samples,
                "exploration_cap": self.exploration_cap,
                "never_explore_task_types":
                    sorted(self.never_explore_task_types),
                "objective": self.objective,
                "prior_strength": self.prior_strength,
                "cold_start": dict(self.cold_start),
                "pins": dict(self.pins),
                "forbidden": sorted(self.forbidden),
                "max_cost_per_job_usd": self.max_cost_per_job_usd,
                "max_cost_per_day_usd": self.max_cost_per_day_usd,
                "max_cost_per_month_usd": self.max_cost_per_month_usd,
                "exploration_budget_usd": self.exploration_budget_usd,
                "drift_window": self.drift_window,
                "drift_drop": self.drift_drop}


@dataclass(frozen=True)
class Outcome:
    """One graded outcome.  Grader is never the model/agent itself."""
    provider: str
    model: str
    version: str
    task_type: str
    success: bool
    grader: str
    evidence_ref: str
    job_id: str = ""
    project_id: str = "default"
    tests_passed: Optional[int] = None
    tests_failed: Optional[int] = None
    verifier_verdict: Optional[str] = None
    defects_found: int = 0
    defects_escaped: int = 0
    retries: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    difficulty: float = 0.5
    held_out: bool = False
    user_disposition: Optional[str] = None   # accepted|edited|rejected
    decision_id: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        _check_str("provider", self.provider)
        _check_str("model", self.model)
        _check_str("version", self.version)
        if self.task_type not in TASK_TYPES:
            raise RoutingError(f"unknown task_type {self.task_type!r}")
        if self.grader not in GRADERS:
            raise RoutingError(
                f"grader {self.grader!r} refused: outcomes must be graded "
                f"by {GRADERS}, never self-graded")
        _check_str("evidence_ref", self.evidence_ref)
        if not (0.0 <= self.difficulty <= 1.0):
            raise RoutingError("difficulty must be within [0, 1]")
        _check_nonneg("cost_usd", self.cost_usd)
        _check_nonneg("latency_seconds", self.latency_seconds)
        for name in ("defects_found", "defects_escaped", "retries", "tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RoutingError(f"{name} must be an int >= 0")
        if self.user_disposition not in (None, "accepted", "edited",
                                         "rejected"):
            raise RoutingError("user_disposition must be accepted|edited|rejected")

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}  # type: ignore[attr-defined]


def wilson_lower_bound(successes: float, n: float, z: float = 1.96) -> float:
    """Wilson score lower bound; honest small-sample uncertainty."""
    if n <= 0:
        return 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(max(0.0, p * (1 - p) / n
                               + z * z / (4 * n * n)))
    return max(0.0, (centre - margin) / denom)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS routing_outcomes (
    id TEXT PRIMARY KEY, seq INTEGER UNIQUE, timestamp TEXT NOT NULL,
    provider TEXT NOT NULL, model TEXT NOT NULL, version TEXT NOT NULL,
    task_type TEXT NOT NULL, success INTEGER NOT NULL, grader TEXT NOT NULL,
    evidence_ref TEXT NOT NULL, job_id TEXT, project_id TEXT,
    tests_passed INTEGER, tests_failed INTEGER, verifier_verdict TEXT,
    defects_found INTEGER, defects_escaped INTEGER, retries INTEGER,
    tokens INTEGER, cost_usd REAL, latency_seconds REAL,
    difficulty REAL, held_out INTEGER, user_disposition TEXT,
    decision_id TEXT, prev_hash TEXT NOT NULL, row_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS routing_decisions (
    id TEXT PRIMARY KEY, seq INTEGER UNIQUE, timestamp TEXT NOT NULL,
    job_id TEXT, project_id TEXT, task_type TEXT NOT NULL, mode TEXT,
    chosen_provider TEXT, chosen_model TEXT, would_provider TEXT,
    would_model TEXT, exploration INTEGER, pinned INTEGER,
    predicted_success REAL, detail_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL, row_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS routing_model_state (
    provider TEXT NOT NULL, model TEXT NOT NULL,
    current_version TEXT NOT NULL, quarantined INTEGER NOT NULL DEFAULT 0,
    quarantine_reason TEXT, updated_at TEXT NOT NULL,
    PRIMARY KEY (provider, model));
CREATE TRIGGER IF NOT EXISTS routing_outcomes_no_update
    BEFORE UPDATE ON routing_outcomes
    BEGIN SELECT RAISE(ABORT, 'routing ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS routing_outcomes_no_delete
    BEFORE DELETE ON routing_outcomes
    BEGIN SELECT RAISE(ABORT, 'routing ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS routing_decisions_no_update
    BEFORE UPDATE ON routing_decisions
    BEGIN SELECT RAISE(ABORT, 'routing decisions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS routing_decisions_no_delete
    BEFORE DELETE ON routing_decisions
    BEGIN SELECT RAISE(ABORT, 'routing decisions are append-only'); END;
"""


class PerformanceLedger:
    """Append-only, hash-chained outcome + decision ledger (SQLite)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- append ----------------------------------------------------------
    def _append(self, table: str, columns: dict) -> dict:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    f"SELECT seq, row_hash FROM {table} "
                    "ORDER BY seq DESC LIMIT 1").fetchone()
                seq = (row["seq"] + 1) if row else 1
                prev = row["row_hash"] if row else "GENESIS"
                record = dict(columns)
                record["seq"] = seq
                record["prev_hash"] = prev
                record["row_hash"] = _hash(record)
                names = ", ".join(record)
                marks = ", ".join("?" for _ in record)
                self._conn.execute(
                    f"INSERT INTO {table} ({names}) VALUES ({marks})",
                    tuple(record.values()))
                self._conn.commit()
                return record
            except Exception:
                self._conn.rollback()
                raise

    def record_outcome(self, outcome: Outcome) -> dict:
        data = outcome.to_dict()
        data["id"] = uuid.uuid4().hex[:16]
        data["timestamp"] = outcome.timestamp or _now()
        data["success"] = 1 if outcome.success else 0
        data["held_out"] = 1 if outcome.held_out else 0
        return self._append("routing_outcomes", data)

    def record_decision(self, detail: Mapping[str, Any]) -> dict:
        chosen = detail.get("chosen") or {}
        would = detail.get("would_choose") or {}
        return self._append("routing_decisions", {
            "id": detail["decision_id"], "timestamp": _now(),
            "job_id": detail.get("job_id", ""),
            "project_id": detail.get("project_id", "default"),
            "task_type": detail["task_type"], "mode": detail.get("mode"),
            "chosen_provider": chosen.get("provider"),
            "chosen_model": chosen.get("model"),
            "would_provider": would.get("provider"),
            "would_model": would.get("model"),
            "exploration": 1 if detail.get("exploration") else 0,
            "pinned": 1 if detail.get("pinned") else 0,
            "predicted_success": detail.get("predicted_success"),
            "detail_json": json.dumps(detail, sort_keys=True, default=str)})

    # -- queries ---------------------------------------------------------
    def outcomes(self, *, provider: Optional[str] = None,
                 model: Optional[str] = None,
                 version: Optional[str] = None,
                 task_type: Optional[str] = None,
                 held_out: Optional[bool] = None,
                 limit: int = 100000) -> list:
        clauses, params = [], []
        for column, value in (("provider", provider), ("model", model),
                              ("version", version),
                              ("task_type", task_type)):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if held_out is not None:
            clauses.append("held_out = ?")
            params.append(1 if held_out else 0)
        sql = "SELECT * FROM routing_outcomes"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY seq LIMIT ?"
        params.append(int(limit))
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params)]

    def decisions(self, limit: int = 1000) -> list:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM routing_decisions ORDER BY seq DESC "
                "LIMIT ?", (int(limit),)).fetchall()
        out = []
        for row in reversed(rows):
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json"))
            out.append(item)
        return out

    def decision(self, decision_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM routing_decisions WHERE id = ?",
                (decision_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["detail"] = json.loads(item.pop("detail_json"))
        return item

    def verify_chain(self) -> dict:
        """Recompute both hash chains; tampering/gaps fail loudly."""
        result = {}
        for table in ("routing_outcomes", "routing_decisions"):
            with self._lock:
                rows = [dict(r) for r in self._conn.execute(
                    f"SELECT * FROM {table} ORDER BY seq")]
            prev, ok, bad = "GENESIS", True, None
            for expected_seq, row in enumerate(rows, start=1):
                stored = row.pop("row_hash")
                if row["seq"] != expected_seq or row["prev_hash"] != prev:
                    ok, bad = False, row.get("id")
                    break
                if _hash(row) != stored:
                    ok, bad = False, row.get("id")
                    break
                prev = stored
            result[table] = {"ok": ok, "rows": len(rows), "bad_id": bad}
        result["ok"] = all(v["ok"] for v in result.values()
                           if isinstance(v, dict))
        return result

    # -- model state: version reset + drift quarantine -------------------
    def set_model_version(self, provider: str, model: str,
                          version: str) -> dict:
        """Version change resets trust: stats filter to current version."""
        _check_str("version", version)
        with self._lock:
            self._conn.execute(
                "INSERT INTO routing_model_state VALUES (?,?,?,0,NULL,?) "
                "ON CONFLICT(provider, model) DO UPDATE SET "
                "current_version=excluded.current_version, "
                "quarantined=0, quarantine_reason=NULL, "
                "updated_at=excluded.updated_at",
                (provider, model, version, _now()))
            self._conn.commit()
        return self.model_state(provider, model)

    def model_state(self, provider: str, model: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM routing_model_state "
                "WHERE provider = ? AND model = ?",
                (provider, model)).fetchone()
        if row is None:
            return {"provider": provider, "model": model,
                    "current_version": None, "quarantined": False,
                    "quarantine_reason": None}
        item = dict(row)
        item["quarantined"] = bool(item["quarantined"])
        return item

    def quarantine(self, provider: str, model: str, reason: str,
                   version: str = "unknown") -> dict:
        with self._lock:
            self._conn.execute(
                "INSERT INTO routing_model_state VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(provider, model) DO UPDATE SET "
                "quarantined=1, quarantine_reason=excluded.quarantine_reason, "
                "updated_at=excluded.updated_at",
                (provider, model, version, 1, reason, _now()))
            self._conn.commit()
        return self.model_state(provider, model)

    def check_drift(self, provider: str, model: str, *,
                    window: int = 10, drop: float = 0.4) -> dict:
        """Quarantine on a sudden outcome drop vs the earlier baseline."""
        rows = self.outcomes(provider=provider, model=model)
        if len(rows) < window * 2:
            return {"drift": False, "reason": "insufficient history",
                    "n": len(rows)}
        recent = rows[-window:]
        baseline = rows[:-window]
        recent_rate = sum(r["success"] for r in recent) / len(recent)
        base_rate = sum(r["success"] for r in baseline) / len(baseline)
        drift = (base_rate - recent_rate) >= drop
        if drift:
            self.quarantine(
                provider, model,
                f"outcome drop {base_rate:.2f}->{recent_rate:.2f} "
                f"over last {window}", version=rows[-1]["version"])
        return {"drift": drift, "baseline_rate": base_rate,
                "recent_rate": recent_rate, "n": len(rows)}

    # -- stats with shrinkage ---------------------------------------------
    def cell_stats(self, provider: str, model: str, task_type: str, *,
                   version: Optional[str] = None,
                   prior_strength: float = 10.0,
                   include_held_out: bool = False) -> dict:
        """Per-cell stats; sparse cells shrink toward the model overall.

        Held-out outcomes are excluded by default: the router never
        tunes on the set it is evaluated on (anti-gaming).
        """
        if version is None:
            version = self.model_state(provider, model)["current_version"]
        cell = [r for r in self.outcomes(provider=provider, model=model,
                                         version=version,
                                         task_type=task_type)
                if include_held_out or not r["held_out"]]
        overall = [r for r in self.outcomes(provider=provider, model=model,
                                            version=version)
                   if include_held_out or not r["held_out"]]
        n = len(cell)
        successes = sum(r["success"] for r in cell)
        overall_rate = (sum(r["success"] for r in overall) / len(overall)
                        if overall else 0.5)
        # Hierarchical shrinkage: prior pseudo-counts at overall rate.
        shrunk_n = n + prior_strength
        shrunk_successes = successes + prior_strength * overall_rate
        # Difficulty-adjusted rate: harder tasks weigh more, countering
        # the router inflating a model with easy assignments.
        weights = [0.5 + float(r["difficulty"]) for r in cell]
        adj_rate = (sum(w * r["success"] for w, r in zip(weights, cell))
                    / sum(weights)) if weights else None
        def _avg(key: str) -> Optional[float]:
            return (sum(float(r[key]) for r in cell) / n) if n else None
        return {
            "provider": provider, "model": model, "version": version,
            "task_type": task_type, "n": n, "successes": successes,
            "raw_rate": (successes / n) if n else None,
            "overall_rate": overall_rate, "overall_n": len(overall),
            "shrunk_rate": shrunk_successes / shrunk_n,
            "wilson_lb": wilson_lower_bound(shrunk_successes, shrunk_n),
            "difficulty_adjusted_rate": adj_rate,
            "avg_cost_usd": _avg("cost_usd"), "avg_tokens": _avg("tokens"),
            "avg_latency_seconds": _avg("latency_seconds"),
            "avg_retries": _avg("retries"),
            "defects_found": sum(r["defects_found"] for r in cell),
            "defects_escaped": sum(r["defects_escaped"] for r in cell),
        }

    def spend(self, *, since_prefix: str = "") -> float:
        """Recorded outcome cost whose timestamp starts with prefix."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) AS total "
                "FROM routing_outcomes WHERE timestamp LIKE ?",
                (since_prefix + "%",)).fetchone()
        return float(row["total"])

    def exploration_spend(self) -> float:
        """Spend attributable to exploration decisions only.

        Outcomes linked to an exploration decision count at their
        recorded cost; exploration decisions with no outcome yet
        count at their chosen candidate's estimated cost, so repeated
        decisions cannot overshoot the sub-envelope before outcomes
        land.  Ordinary (non-exploration) spend never counts here.
        """
        total = 0.0
        outcome_cost: dict = {}
        for row in self.outcomes(limit=100000):
            if row.get("decision_id"):
                outcome_cost[row["decision_id"]] = \
                    outcome_cost.get(row["decision_id"], 0.0) \
                    + float(row.get("cost_usd") or 0.0)
        for row in self.decisions(limit=100000):
            if not row.get("exploration"):
                continue
            if row["id"] in outcome_cost:
                total += outcome_cost[row["id"]]
            else:
                chosen = (row.get("detail") or {}).get("chosen") or {}
                total += float(chosen.get("est_cost_per_call_usd") or 0.0)
        return total

    def exploration_share(self, window: int = 100) -> dict:
        rows = self.decisions(limit=window)
        eligible = [r for r in rows
                    if r["detail"].get("exploration_eligible")]
        explored = [r for r in eligible if r["exploration"]]
        return {"eligible": len(eligible), "explored": len(explored),
                "share": (len(explored) / len(eligible)) if eligible else 0.0}


@dataclass(frozen=True)
class RoutingDecision:
    decision_id: str
    task_type: str
    mode: str                       # shadow | active | off | pinned
    chosen: ModelCandidate          # what actually executes
    would_choose: ModelCandidate    # adaptive choice (== chosen if active)
    exploration: bool
    exploration_eligible: bool
    pinned: bool
    predicted_success: Optional[float]
    reason: str
    eliminated: tuple               # ((model_key, reason), ...)
    scores: tuple                   # ((model_key, score, n, wilson), ...)
    record_hash: str = ""

    def to_dict(self) -> dict:
        return {"decision_id": self.decision_id,
                "task_type": self.task_type, "mode": self.mode,
                "chosen": self.chosen.to_dict(),
                "would_choose": self.would_choose.to_dict(),
                "exploration": self.exploration,
                "exploration_eligible": self.exploration_eligible,
                "pinned": self.pinned,
                "predicted_success": self.predicted_success,
                "reason": self.reason,
                "eliminated": [list(e) for e in self.eliminated],
                "scores": [list(s) for s in self.scores],
                "record_hash": self.record_hash}

    def explain(self) -> str:
        lines = [
            f"decision {self.decision_id} task={self.task_type} "
            f"mode={self.mode}",
            f"chosen: {self.chosen.key}"
            + (" (human pin)" if self.pinned else "")
            + (" (exploration)" if self.exploration else ""),
        ]
        if self.would_choose.key != self.chosen.key:
            lines.append(f"shadow would-choose: {self.would_choose.key} "
                         "(not executed; fixed routing decided)")
        lines.append(f"reason: {self.reason}")
        if self.predicted_success is not None:
            lines.append("predicted success (shrunk rate): "
                         f"{self.predicted_success:.3f}")
        for key, score, n, wilson in self.scores:
            lines.append(f"  candidate {key}: score={score:.4f} "
                         f"n={n} wilson_lb={wilson:.3f}")
        for key, why in self.eliminated:
            lines.append(f"  eliminated {key}: {why}")
        return "\n".join(lines)


class AdaptiveRouter:
    """Measured selection over candidates, shadow-first by default."""

    def __init__(self, ledger: PerformanceLedger,
                 candidates: Sequence[ModelCandidate],
                 config: Optional[RoutingConfig] = None) -> None:
        if not candidates:
            raise RoutingError("at least one model candidate is required")
        self.ledger = ledger
        self.candidates = list(candidates)
        self.config = config or RoutingConfig()

    # -- helpers ----------------------------------------------------------
    def _find(self, model_ref: str) -> Optional[ModelCandidate]:
        for cand in self.candidates:
            if model_ref in (cand.model, f"{cand.provider}/{cand.model}",
                             cand.key):
                return cand
        return None

    def _score(self, cand: ModelCandidate, stats: Mapping[str, Any]) -> float:
        wilson = float(stats["wilson_lb"])
        avg_cost = stats["avg_cost_usd"]
        cost = float(avg_cost) if avg_cost is not None \
            else cand.est_cost_per_call_usd
        if self.config.objective == "success":
            return wilson - min(0.05, cost)  # tiny cost tie-break only
        # success per USD, smoothed so free/local models don't explode.
        return wilson / (0.001 + cost)

    def _budget_remaining(self, job_spent: float) -> dict:
        cfg = self.config
        today = _now()[:10]
        month = _now()[:7]
        remaining = {}
        if cfg.max_cost_per_job_usd is not None:
            remaining["job"] = cfg.max_cost_per_job_usd - job_spent
        if cfg.max_cost_per_day_usd is not None:
            remaining["day"] = (cfg.max_cost_per_day_usd
                                - self.ledger.spend(since_prefix=today))
        if cfg.max_cost_per_month_usd is not None:
            remaining["month"] = (cfg.max_cost_per_month_usd
                                  - self.ledger.spend(since_prefix=month))
        return remaining

    def decide(self, *, task_type: Optional[str] = None,
               task_text: str = "", role: Optional[str] = None,
               job_id: str = "", project_id: str = "default",
               risk: str = "normal", privacy_class: str = "standard",
               require_structured: bool = False,
               pin: Optional[str] = None,
               job_spent_usd: float = 0.0,
               record: bool = True) -> RoutingDecision:
        cfg = self.config
        task_type = classify_task(task_text, hint=task_type, role=role)
        if risk not in ("low", "normal", "high", "sensitive"):
            raise RoutingError(f"unknown risk {risk!r}")
        eliminated: list = []
        eligible: list = []
        remaining = self._budget_remaining(job_spent_usd)
        budget_cap = min(remaining.values()) if remaining else None
        for cand in self.candidates:
            why = None
            state = self.ledger.model_state(cand.provider, cand.model)
            if (cand.model in cfg.forbidden
                    or f"{cand.provider}/{cand.model}" in cfg.forbidden):
                why = "forbidden by config"
            elif state["quarantined"]:
                why = f"quarantined: {state['quarantine_reason']}"
            elif not cand.privacy_ok(privacy_class):
                why = (f"privacy class {privacy_class} exceeds candidate "
                       f"max {cand.max_privacy}")
            elif require_structured and not cand.structured_reliable:
                why = "structured output required, not declared reliable"
            elif (budget_cap is not None
                    and cand.est_cost_per_call_usd > budget_cap):
                why = (f"estimated cost ${cand.est_cost_per_call_usd:.4f} "
                       f"exceeds remaining budget ${budget_cap:.4f}")
            if why:
                eliminated.append((cand.key, why))
            else:
                eligible.append(cand)
        # Human pin: config pins (task type, then project) or explicit.
        # Checked before the no-eligible raise so a pin refused by a
        # hard constraint says so, rather than a generic failure.
        pin_ref = pin or cfg.pins.get(task_type) or cfg.pins.get(project_id)
        pinned_cand = self._find(pin_ref) if pin_ref else None
        if pin_ref and pinned_cand is None:
            raise RoutingError(f"pinned model {pin_ref!r} is not a candidate")
        if pinned_cand is not None and pinned_cand not in eligible:
            reason = dict(eliminated).get(pinned_cand.key, "ineligible")
            raise RoutingError(
                f"pin {pin_ref!r} refused by hard constraint: {reason}")
        if not eligible:
            raise RoutingError(
                "no eligible model candidate: "
                + "; ".join(f"{k}: {w}" for k, w in eliminated))

        stats = {c.key: self.ledger.cell_stats(
            c.provider, c.model, task_type,
            version=c.version, prior_strength=cfg.prior_strength)
            for c in eligible}
        scores = tuple(sorted(
            ((c.key, round(self._score(c, stats[c.key]), 6),
              stats[c.key]["n"], round(stats[c.key]["wilson_lb"], 6))
             for c in eligible),
            key=lambda item: item[1], reverse=True))
        mature = [c for c in eligible
                  if stats[c.key]["n"] >= cfg.min_samples]
        cold = self._find(cfg.cold_start.get(task_type, ""))
        fixed = pinned_cand or (cold if cold in eligible else None) \
            or eligible[0]

        exploration = False
        exploration_eligible = (
            cfg.mode == "active" and task_type in cfg.active_task_types
            and task_type not in cfg.never_explore_task_types
            and risk in ("low", "normal") and pinned_cand is None
            and len(mature) >= 1 and len(eligible) >= 2)
        if mature:
            adaptive = max(mature, key=lambda c: self._score(c, stats[c.key]))
            basis = (f"adaptive: {adaptive.key} best "
                     f"{cfg.objective} among {len(mature)} mature cells "
                     f"(min_samples={cfg.min_samples})")
        else:
            adaptive = fixed
            basis = (f"cold start: no cell has >={cfg.min_samples} graded "
                     f"outcomes; config default {fixed.key}")
        would = adaptive

        active = (cfg.mode == "active"
                  and task_type in cfg.active_task_types)
        if pinned_cand is not None:
            chosen, mode = pinned_cand, "pinned"
            reason = f"human pin {pin_ref!r} beats policy; {basis}"
            would = pinned_cand
        elif cfg.mode == "off":
            chosen, mode, would = fixed, "off", fixed
            reason = f"adaptive routing off; fixed routing; {basis}"
        elif not active:
            chosen, mode = fixed, "shadow"
            reason = (f"shadow mode: fixed routing executes, adaptive "
                      f"choice logged; {basis}")
        else:
            chosen, mode = adaptive, "active"
            reason = basis
            # Capped exploration: deterministic per job, cap enforced
            # against the decision log share, budget sub-envelope checked.
            if exploration_eligible and cfg.exploration_cap > 0:
                share = self.ledger.exploration_share()
                projected = ((share["explored"] + 1)
                             / (share["eligible"] + 1))
                draw = int(_hash({"job": job_id, "task": task_type,
                                  "n": share["eligible"]})[:8], 16) / 0xFFFFFFFF
                others = [c for c in eligible if c.key != adaptive.key]
                explore_cand = (min(others,
                                    key=lambda c: stats[c.key]["n"])
                                if others else None)
                # Sub-envelope is charged against exploration spend
                # (not total ledger spend) including this call's
                # estimated cost.
                explore_cost_ok = (
                    explore_cand is not None and (
                        cfg.exploration_budget_usd is None
                        or self.ledger.exploration_spend()
                        + explore_cand.est_cost_per_call_usd
                        <= cfg.exploration_budget_usd + 1e-9))
                if (draw < cfg.exploration_cap
                        and projected <= cfg.exploration_cap + 1e-9
                        and explore_cost_ok and others):
                    chosen = explore_cand
                    exploration = True
                    reason = (f"exploration (cap {cfg.exploration_cap:.0%}, "
                              f"share {share['share']:.1%}): sampling "
                              f"{chosen.key} for evidence; {basis}")
        # predicted_success is the adaptive (would-choose) model's
        # prediction -- in shadow mode that is NOT the executed fixed
        # choice, and calibration must not validate fixed routing
        # under an adaptive label.
        predicted = stats[would.key]["shrunk_rate"] \
            if stats[would.key]["n"] else None
        decision = RoutingDecision(
            decision_id=uuid.uuid4().hex[:16], task_type=task_type,
            mode=mode, chosen=chosen, would_choose=would,
            exploration=exploration,
            exploration_eligible=bool(exploration_eligible),
            pinned=pinned_cand is not None,
            predicted_success=predicted, reason=reason,
            eliminated=tuple(eliminated), scores=scores)
        detail = decision.to_dict()
        detail.update({"job_id": job_id, "project_id": project_id,
                       "risk": risk, "privacy_class": privacy_class,
                       "budget_remaining": remaining,
                       "config_mode": cfg.mode})
        detail["record_hash"] = _hash(detail)
        object.__setattr__(decision, "record_hash", detail["record_hash"])
        if record:
            self.ledger.record_decision(detail)
        return decision

    def explain(self, decision_id: str) -> str:
        row = self.ledger.decision(decision_id)
        if row is None:
            raise RoutingError(f"unknown decision {decision_id!r}")
        detail = row["detail"]
        lines = [
            f"decision {decision_id} task={detail['task_type']} "
            f"mode={detail['mode']} risk={detail.get('risk')} "
            f"privacy={detail.get('privacy_class')}",
            f"chosen: {detail['chosen']['provider']}/"
            f"{detail['chosen']['model']}@{detail['chosen']['version']}"
            + (" (pin)" if detail["pinned"] else "")
            + (" (exploration)" if detail["exploration"] else ""),
        ]
        would = detail["would_choose"]
        if would["model"] != detail["chosen"]["model"]:
            lines.append(f"shadow would-choose: {would['provider']}/"
                         f"{would['model']} (not executed)")
        lines.append(f"reason: {detail['reason']}")
        if detail.get("predicted_success") is not None:
            lines.append("predicted success: "
                         f"{detail['predicted_success']:.3f}")
        for key, score, n, wilson in detail["scores"]:
            lines.append(f"  candidate {key}: score={score} n={n} "
                         f"wilson_lb={wilson}")
        for key, why in detail["eliminated"]:
            lines.append(f"  eliminated {key}: {why}")
        lines.append(f"record_hash: {detail['record_hash']}")
        return "\n".join(lines)

    def stats_report(self) -> dict:
        """Dashboard/CLI data: per model x task-type cells + calibration.

        Includes ledger-only cells: graded outcomes recorded for an
        executed model/version that is not a current candidate (e.g.
        the configured model a shadow-mode job actually ran, or a
        superseded version) still show up, so dashboard routing views
        reflect what real jobs fed the ledger.
        """
        cells = []
        seen = set()
        for cand in self.candidates:
            for task_type in TASK_TYPES:
                stats = self.ledger.cell_stats(
                    cand.provider, cand.model, task_type,
                    version=cand.version,
                    prior_strength=self.config.prior_strength)
                if stats["n"]:
                    stats = dict(stats, candidate=True)
                    cells.append(stats)
                    seen.add((cand.provider, cand.model, cand.version,
                              task_type))
        ledger_cells = {(r["provider"], r["model"], r["version"],
                         r["task_type"])
                        for r in self.ledger.outcomes()}
        for provider, model, version, task_type in sorted(ledger_cells):
            if (provider, model, version, task_type) in seen:
                continue
            stats = self.ledger.cell_stats(
                provider, model, task_type, version=version,
                prior_strength=self.config.prior_strength)
            if stats["n"]:
                cells.append(dict(stats, candidate=False))
        return {"mode": self.config.mode,
                "min_samples": self.config.min_samples,
                "exploration": self.ledger.exploration_share(),
                "cells": cells,
                "calibration": calibration(self.ledger),
                "chain": self.ledger.verify_chain()}


def calibration(ledger: PerformanceLedger) -> dict:
    """Predicted vs actual success for decisions with graded outcomes.

    Only decisions where the executed model is the would-choose model
    (active/pinned) are paired: in shadow mode the outcome belongs
    to the fixed choice, while predicted_success describes the
    adaptive would-choose, so pairing them would validate the wrong
    model.
    """
    outcomes = {r["decision_id"]: r for r in ledger.outcomes()
                if r["decision_id"]}
    pairs = []
    for row in ledger.decisions(limit=10000):
        predicted = row["predicted_success"]
        outcome = outcomes.get(row["id"])
        detail = row.get("detail") or {}
        chosen = detail.get("chosen") or {}
        would = detail.get("would_choose") or {}
        same_model = (
            chosen.get("provider") == would.get("provider")
            and chosen.get("model") == would.get("model"))
        if predicted is not None and outcome is not None and same_model:
            pairs.append((float(predicted), int(outcome["success"])))
    if not pairs:
        return {"n": 0, "brier": None, "mean_predicted": None,
                "actual_rate": None, "calibration_error": None}
    brier = sum((p - a) ** 2 for p, a in pairs) / len(pairs)
    mean_p = sum(p for p, _ in pairs) / len(pairs)
    actual = sum(a for _, a in pairs) / len(pairs)
    return {"n": len(pairs), "brier": round(brier, 6),
            "mean_predicted": round(mean_p, 6),
            "actual_rate": round(actual, 6),
            "calibration_error": round(abs(mean_p - actual), 6)}


def evaluate_routing_benefit(records: Sequence[Mapping[str, Any]]) -> dict:
    """Adaptive vs best-fixed on held-out scripted/graded records.

    Each record: {task_type, outcomes: {model: (success, cost)},
    adaptive_choice, fixed_choice}.  Held-out only by construction --
    callers pass the held-out set; regret is vs the per-task oracle.
    """
    if not records:
        raise RoutingError("no records to evaluate")
    def _totals(key: str) -> tuple:
        success = cost = 0.0
        for record in records:
            ok, spent = record["outcomes"][record[key]]
            success += 1 if ok else 0
            cost += float(spent)
        return success, cost
    adaptive_ok, adaptive_cost = _totals("adaptive_choice")
    fixed_ok, fixed_cost = _totals("fixed_choice")
    oracle_ok = sum(1 for r in records
                    if any(v[0] for v in r["outcomes"].values()))
    n = len(records)
    return {"n": n,
            "adaptive_success_rate": adaptive_ok / n,
            "fixed_success_rate": fixed_ok / n,
            "adaptive_cost_usd": round(adaptive_cost, 6),
            "fixed_cost_usd": round(fixed_cost, 6),
            "regret_vs_oracle": (oracle_ok - adaptive_ok) / n,
            "benefit_or_neutral": bool(
                adaptive_ok >= fixed_ok and adaptive_cost <= fixed_cost
                or adaptive_ok > fixed_ok)}


class LocalModelBackend(InferenceBackend):
    """Ollama-style local inference adapter (stub/fake transport).

    No network by default: without an injected ``transport`` callable
    every call raises InferenceUnavailable -- a local model is never
    silently assumed present.  Transport receives the Ollama-style
    payload dict and returns the parsed response dict.
    """

    def __init__(self, name: str = "local",
                 endpoint: str = "http://127.0.0.1:11434",
                 model: str = "local-stub",
                 transport: Optional[Callable[[dict], Any]] = None,
                 capabilities: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(name, capabilities or {
            "local": True, "ollama_style": True, "stub": transport is None})
        self.endpoint = endpoint
        self.model = model
        self.transport = transport
        self.calls: list = []

    @staticmethod
    def build_payload(messages: Sequence[Mapping[str, Any]], *,
                      model: str,
                      max_tokens: Optional[int] = None) -> dict:
        payload: dict = {"model": model,
                         "messages": [dict(m) for m in messages],
                         "stream": False}
        if max_tokens is not None:
            payload["options"] = {"num_predict": int(max_tokens)}
        return payload

    @staticmethod
    def parse_response(data: Mapping[str, Any], *, model: str) -> dict:
        message = data.get("message") or {}
        content = message.get("content", "") if isinstance(message, Mapping) \
            else ""
        prompt = int(data.get("prompt_eval_count") or 0)
        completion = int(data.get("eval_count") or 0)
        return {"content": str(content), "model": data.get("model") or model,
                "usage": {"prompt_tokens": prompt,
                          "completion_tokens": completion,
                          "total_tokens": prompt + completion,
                          "cost": 0.0}}

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kwargs):
        chosen_model = model or self.model
        payload = self.build_payload(messages, model=chosen_model,
                                     max_tokens=max_tokens)
        self.calls.append(payload)
        if self.transport is None:
            raise InferenceUnavailable(
                f"{self.name}: no local model transport configured "
                f"(endpoint {self.endpoint} not contacted)")
        result = self.transport(payload)
        if hasattr(result, "__await__"):
            result = await result
        if not isinstance(result, Mapping):
            raise InferenceUnavailable(
                f"{self.name}: transport returned non-mapping response")
        return self.parse_response(result, model=chosen_model)


def joint_decide(router: AdaptiveRouter, *,
                 compute_candidates: Sequence[ComputeCandidate],
                 placement_policy: PlacementPolicy | str =
                 PlacementPolicy.LOCAL_PREFERRED,
                 task_type: Optional[str] = None, task_text: str = "",
                 job_id: str = "", project_id: str = "default",
                 risk: str = "normal", privacy_class: str = "standard",
                 require_structured: bool = False,
                 pin: Optional[str] = None,
                 job_spent_usd: float = 0.0) -> dict:
    """Joint compute+model routing with one auditable decision record.

    Privacy is a hard constraint on BOTH layers: local_only/personal/
    secrets_adjacent payloads stay on local compute AND local models;
    a cheaper cloud model never receives a higher-class payload.
    """
    local_only = privacy_class in ("local_only", "personal",
                                   "secrets_adjacent")
    requirements = JobRequirements(
        job_id=job_id or "job", privacy_class=privacy_class,
        local_only=local_only,
        min_tier=IsolationTier.NONE)
    chosen_compute, placement = select_backend(
        placement_policy, list(compute_candidates), requirements)
    if chosen_compute is None:
        raise RoutingError(
            "no eligible compute backend: " + placement.reason
            + ("; " + "; ".join(f"{n}: {w}"
                                for n, w in placement.eliminated)
               if placement.eliminated else ""))
    decision = router.decide(
        task_type=task_type, task_text=task_text, job_id=job_id,
        project_id=project_id, risk=risk, privacy_class=privacy_class,
        require_structured=require_structured, pin=pin,
        job_spent_usd=job_spent_usd)
    combo = (f"{'cloud' if chosen_compute.is_cloud else 'local'} "
             f"compute + {decision.chosen.location} model")
    record = {
        "job_id": job_id, "project_id": project_id,
        "privacy_class": privacy_class, "combination": combo,
        "compute": {"chosen": placement.chosen,
                    "policy": placement.policy.value,
                    "reason": placement.reason,
                    "record_hash": placement.record_hash,
                    "eliminated": [list(e) for e in placement.eliminated]},
        "model": decision.to_dict(),
        "est_latency_seconds": decision.chosen.est_latency_seconds,
        "est_cost_usd": decision.chosen.est_cost_per_call_usd,
    }
    record["joint_record_hash"] = _hash(record)
    return record


def record_job_outcome(ledger: PerformanceLedger, *, provider: str,
                       model: str, version: str, task_type: str,
                       success: bool, evidence_ref: str,
                       grader: str = "verifier", **kwargs: Any) -> dict:
    """Loop hook: graded outcome only (verifier/tests/user/benchmark)."""
    return ledger.record_outcome(Outcome(
        provider=provider, model=model, version=version,
        task_type=task_type, success=success, grader=grader,
        evidence_ref=evidence_ref, **kwargs))


__all__ = [
    "TASK_TYPES", "ROLE_TO_TASK_TYPE", "GRADERS", "PRIVACY_RANK",
    "COLD_START_DEFAULTS", "RoutingError", "classify_task",
    "ModelCandidate", "default_candidates", "RoutingConfig", "Outcome",
    "wilson_lower_bound", "PerformanceLedger", "RoutingDecision",
    "AdaptiveRouter", "calibration", "evaluate_routing_benefit",
    "LocalModelBackend", "joint_decide", "record_job_outcome",
]
