"""Structured model client + per-job budget ledger (v1.2 Phase 3).

The coding loop talks to models only through here.  Responsibilities:

- **Budget first, cost reserved preventively (F8).**  Every attempt
  (including JSON repair attempts) reserves against a
  :class:`BudgetLedger` before the call and settles with the
  provider-reported usage/cost afterwards; settlement releases the
  unused part of the reservation.  The cost reservation is an estimate
  plus configurable headroom: derived from estimated tokens x the
  model's configured price when known, else from a configured per-call
  estimate, else -- price unknown -- the *entire remaining* cost
  envelope (fail closed: an unpriced call could cost anything, so
  unpriced calls serialise against a shared envelope instead of racing
  past the cap).  The ledger check-and-hold is atomic, so concurrent
  calls/jobs sharing one ledger cannot hold reservations summing past
  the cap.  Residual provider variance: a call can still *settle*
  above its reservation (actual price/token usage above the estimate,
  or cost the provider never reports, accounted as 0 when no estimate
  basis exists); that overage is recorded raw, exposed in the
  snapshot, and blocks further reserves while over the cap.  The
  preventive bound is therefore: settled overshoot <= sum over
  in-flight calls of (actual - reserved), with at most one unpriced
  call in flight per envelope.
- **Routing.**  Structured-output roles default to DeepSeek-V4.1-Flash:
  live verification showed GLM-5.3-Flash's reasoning overhead truncates
  JSON at small ``max_tokens``.  GLM stays the ``reasoning`` default.
  When the client wraps a direct backend the routed model is passed
  explicitly; when it wraps an :class:`InferenceRouter`, the router's
  assignments and human pins govern (pins must beat policy, and
  ``InferenceRouter.chat`` takes no ``model=``), so ``routing`` then
  only records the requested model.
- **Untrusted output.**  Model text is parsed with :func:`extract_json`
  and optionally checked by a caller-supplied validator.  Malformed
  output gets a bounded number of repair calls with the error fed back,
  then :class:`ModelOutputError`.  Nothing here executes model output.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from ..core.inference_backend import (
    InferenceRouter, InferenceUnavailable, ModelAssignment)


class ModelOutputError(RuntimeError):
    """Model output was unusable, or the backend call itself failed."""


class BudgetExceededError(RuntimeError):
    """A reserve would exceed (or already exceeded) the job budget."""


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_positive_number(name: str, value: Any) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


@dataclass
class JobBudget:
    """Hard caps for one coding job.  All limits must be positive."""

    max_calls: int = 20
    max_tokens: int = 60000
    max_cost_usd: float = 1.0
    max_wall_seconds: float = 1800

    def __post_init__(self) -> None:
        _validate_positive_int("max_calls", self.max_calls)
        _validate_positive_int("max_tokens", self.max_tokens)
        self.max_cost_usd = _validate_positive_number(
            "max_cost_usd", self.max_cost_usd)
        self.max_wall_seconds = _validate_positive_number(
            "max_wall_seconds", self.max_wall_seconds)

    def to_dict(self) -> dict:
        return {
            "max_calls": self.max_calls,
            "max_tokens": self.max_tokens,
            "max_cost_usd": self.max_cost_usd,
            "max_wall_seconds": self.max_wall_seconds,
        }


def _usage_tokens(usage: Mapping[str, Any]) -> int:
    """Total tokens from a usage dict, strict about malformed values.

    Prefers ``total_tokens``; otherwise sums prompt/completion (or the
    input/output aliases).  Raises ValueError on negative/non-numeric
    counts so a direct ledger caller notices bad provider data.
    """
    def count(key: str) -> Optional[int]:
        if key not in usage or usage[key] is None:
            return None
        value = usage[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value < 0:
            raise ValueError(f"usage[{key!r}] must be a non-negative number, "
                             f"got {value!r}")
        return int(value)

    total = count("total_tokens")
    if total is not None:
        return total
    prompt = count("prompt_tokens")
    if prompt is None:
        prompt = count("input_tokens") or 0
    completion = count("completion_tokens")
    if completion is None:
        completion = count("output_tokens") or 0
    return prompt + completion


def _usage_cost(usage: Mapping[str, Any]) -> Optional[float]:
    for key in ("cost", "cost_usd"):
        value = usage.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value < 0:
            raise ValueError(f"usage[{key!r}] must be a non-negative number, "
                             f"got {value!r}")
        return float(value)
    return None


class BudgetLedger:
    """Thread-safe reserve/settle accounting against a :class:`JobBudget`.

    ``reserve`` atomically checks the call, token, cost and wall-clock
    caps (counting the call and holding the estimates against the
    token/cost caps, so concurrent reserves cannot jointly overshoot)
    and returns a reservation id.  ``settle`` records the actual usage:
    raw totals are kept even past a cap, the excess is exposed as
    overage, and later reserves are denied while over.  ``release`` is
    only for a call that never happened; it refunds the call count.
    """

    def __init__(self, budget: JobBudget, *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if not isinstance(budget, JobBudget):
            raise TypeError("BudgetLedger requires a JobBudget")
        self.budget = budget
        self._clock = clock
        self._started_at = clock()
        self._lock = threading.Lock()
        self._calls = 0
        self._settled = 0
        self._tokens = 0
        self._cost_usd = 0.0
        self._reserved_tokens = 0
        self._reserved_cost_usd = 0.0
        self._reservations: dict = {}

    # -- internals (call with the lock held) ------------------------------
    def _elapsed_locked(self) -> float:
        return max(0.0, self._clock() - self._started_at)

    def _snapshot_locked(self) -> dict:
        budget = self.budget
        return {
            "calls": self._calls,
            "settled_calls": self._settled,
            "tokens": self._tokens,
            "cost_usd": self._cost_usd,
            "reserved_tokens": self._reserved_tokens,
            "reserved_cost_usd": self._reserved_cost_usd,
            "overage_tokens": max(0, self._tokens - budget.max_tokens),
            "overage_cost_usd": max(0.0, self._cost_usd - budget.max_cost_usd),
            "open_reservations": len(self._reservations),
            "reservations": [
                {"reservation_id": rid,
                 "estimated_tokens": r["estimated_tokens"],
                 "estimated_cost_usd": r["estimated_cost_usd"]}
                for rid, r in sorted(self._reservations.items())],
            "remaining_calls": max(0, budget.max_calls - self._calls),
            "remaining_tokens": max(
                0, budget.max_tokens - self._tokens - self._reserved_tokens),
            "remaining_cost_usd": max(
                0.0, budget.max_cost_usd - self._cost_usd
                - self._reserved_cost_usd),
            "elapsed_wall_seconds": self._elapsed_locked(),
            "budget": budget.to_dict(),
        }

    # -- public API ---------------------------------------------------------
    def reserve(self, estimated_tokens: int,
                estimated_cost: float = 0.0) -> str:
        """Reserve one call; raises :class:`BudgetExceededError` if capped."""
        if isinstance(estimated_tokens, bool) \
                or not isinstance(estimated_tokens, int) \
                or estimated_tokens < 0:
            raise ValueError(
                f"estimated_tokens must be a non-negative int, "
                f"got {estimated_tokens!r}")
        if isinstance(estimated_cost, bool) \
                or not isinstance(estimated_cost, (int, float)) \
                or not math.isfinite(estimated_cost) or estimated_cost < 0:
            raise ValueError(
                f"estimated_cost must be a non-negative finite number, "
                f"got {estimated_cost!r}")
        estimated_cost = float(estimated_cost)
        with self._lock:
            budget = self.budget
            elapsed = self._elapsed_locked()
            if elapsed > budget.max_wall_seconds:
                raise BudgetExceededError(
                    f"job wall-clock budget exceeded: {elapsed:.1f}s > "
                    f"{budget.max_wall_seconds}s")
            if self._calls + 1 > budget.max_calls:
                raise BudgetExceededError(
                    f"job call budget exceeded: {self._calls} calls already "
                    f"reserved, max {budget.max_calls}")
            if self._tokens > budget.max_tokens \
                    or self._tokens + self._reserved_tokens \
                    + estimated_tokens > budget.max_tokens:
                raise BudgetExceededError(
                    f"job token budget exceeded: {self._tokens} settled + "
                    f"{self._reserved_tokens} reserved + {estimated_tokens} "
                    f"estimated > {budget.max_tokens}")
            if self._cost_usd > budget.max_cost_usd \
                    or self._cost_usd + self._reserved_cost_usd \
                    + estimated_cost > budget.max_cost_usd + 1e-12:
                raise BudgetExceededError(
                    f"job cost budget exceeded: ${self._cost_usd:.6f} settled "
                    f"+ ${self._reserved_cost_usd:.6f} reserved + "
                    f"${estimated_cost:.6f} estimated > "
                    f"${budget.max_cost_usd:.6f}")
            reservation_id = uuid.uuid4().hex
            self._reservations[reservation_id] = {
                "estimated_tokens": estimated_tokens,
                "estimated_cost_usd": estimated_cost,
            }
            self._calls += 1
            self._reserved_tokens += estimated_tokens
            self._reserved_cost_usd += estimated_cost
            return reservation_id

    def settle(self, reservation_id: str, usage: Optional[Mapping[str, Any]],
               cost: Optional[float] = None) -> dict:
        """Record actual usage for a reserved call; returns a snapshot.

        ``cost`` wins over ``usage["cost"]``/``usage["cost_usd"]``.  If no
        actual cost is known (``None`` everywhere) the reserved estimate
        stands, which is the conservative accounting choice.  Settling
        the same reservation twice raises KeyError and never double-counts.
        """
        usage = {} if usage is None else usage
        if not isinstance(usage, Mapping):
            raise ValueError("usage must be a mapping or None")
        # Validate before mutating so bad provider data leaves the
        # reservation open for a corrected settle/release.
        actual_tokens = _usage_tokens(usage)
        actual_cost = cost if cost is not None else _usage_cost(usage)
        if actual_cost is not None:
            if isinstance(actual_cost, bool) \
                    or not isinstance(actual_cost, (int, float)) \
                    or not math.isfinite(actual_cost) or actual_cost < 0:
                raise ValueError(
                    f"cost must be a non-negative finite number, "
                    f"got {actual_cost!r}")
            actual_cost = float(actual_cost)
        with self._lock:
            reservation = self._reservations.pop(reservation_id, None)
            if reservation is None:
                raise KeyError(f"unknown or settled reservation {reservation_id!r}")
            self._reserved_tokens -= reservation["estimated_tokens"]
            self._reserved_cost_usd -= reservation["estimated_cost_usd"]
            self._tokens += actual_tokens
            self._cost_usd += (reservation["estimated_cost_usd"]
                               if actual_cost is None else actual_cost)
            self._settled += 1
            return self._snapshot_locked()

    def release(self, reservation_id: str) -> dict:
        """Cancel a reservation for a call that never happened.

        Refunds the call count and the held estimates.  Unknown or
        already-settled ids raise KeyError.
        """
        with self._lock:
            reservation = self._reservations.pop(reservation_id, None)
            if reservation is None:
                raise KeyError(f"unknown or settled reservation {reservation_id!r}")
            self._reserved_tokens -= reservation["estimated_tokens"]
            self._reserved_cost_usd -= reservation["estimated_cost_usd"]
            self._calls -= 1
            return self._snapshot_locked()

    def snapshot(self) -> dict:
        """JSON-safe accounting snapshot (see module docstring)."""
        with self._lock:
            return self._snapshot_locked()

    def seed_prior_spend(self, *, calls: int, tokens: int,
                         cost_usd: float,
                         budget: Optional[JobBudget] = None) -> bool:
        """Seed a *fresh* ledger with a resumed job's prior spend.

        Production builds a fresh client (fresh ledger) per job
        invocation, so without seeding the call/token/cost caps reset
        on every resume/approve/restart.  Seeding only applies when
        nothing has been reserved yet -- a ledger already counting
        this process's calls must never double-count checkpoint
        spend.  ``budget`` (the persisted per-job caps) replaces the
        default caps under the same fresh-ledger condition.
        Returns True when seeded.
        """
        for name, value in (("calls", calls), ("tokens", tokens)):
            if isinstance(value, bool) or not isinstance(value, int) \
                    or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if isinstance(cost_usd, bool) \
                or not isinstance(cost_usd, (int, float)) \
                or not math.isfinite(cost_usd) or cost_usd < 0:
            raise ValueError("cost_usd must be a non-negative finite number")
        with self._lock:
            if self._calls or self._reservations:
                return False
            if budget is not None:
                if not isinstance(budget, JobBudget):
                    raise TypeError("budget must be a JobBudget")
                self.budget = budget
            self._calls = calls
            self._settled = calls
            self._tokens = tokens
            self._cost_usd = float(cost_usd)
            return True


#: Role -> model defaults.  Structured-output roles prefer DeepSeek:
#: GLM-5.3-Flash reasoning overhead truncates JSON at small max_tokens
#: (live finding, v1.1.1 verification).  Reasoning keeps GLM.
DEFAULT_ROUTING = {
    "planning": "DeepSeek-V4.1-Flash",
    "coding": "DeepSeek-V4.1-Flash",
    "debugging": "DeepSeek-V4.1-Flash",
    "review": "DeepSeek-V4.1-Flash",
    "structured": "DeepSeek-V4.1-Flash",
    "generation": "DeepSeek-V4.1-Flash",
    "reasoning": "GLM-5.3-Flash",
}


def _balanced_candidate(text: str, start: int) -> Optional[str]:
    """Balanced {...}/[...] substring starting at ``start``, or None.

    String-aware: braces inside JSON strings (and escaped quotes) do
    not affect nesting.
    """
    closers = {"{": "}", "[": "]"}
    stack = [closers[text[start]]]
    in_string = False
    escaped = False
    for index in range(start + 1, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in closers:
            stack.append(closers[char])
        elif char in ("}", "]"):
            if char != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return text[start:index + 1]
    return None


def extract_json(text: Any) -> Optional[Any]:
    """First parseable JSON object/array in ``text``, else None.

    Handles code fences and prose around the JSON, nested structures,
    and braces/brackets inside strings.  A balanced-but-unparseable
    candidate (e.g. a ``{placeholder}`` in prose) does not stop the
    search: later candidates are tried.  Only dict/list results count.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    for start, char in enumerate(text):
        if char not in ("{", "["):
            continue
        candidate = _balanced_candidate(text, start)
        if candidate is None:
            continue
        try:
            parsed = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(parsed, (dict, list)):
            return parsed
    return None


def _content_text(message: Mapping[str, Any]) -> str:
    content = message.get("content", "")
    return content if isinstance(content, str) else str(content)


def _truncate(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = "…[truncated]"
    if limit <= len(marker):
        return text[:limit]
    return text[:limit - len(marker)] + marker


def compact_messages(messages: Sequence[Mapping[str, Any]],
                     max_chars: int) -> list:
    """Fit ``messages`` into ``max_chars`` of content, no model call.

    Leading system messages and the most recent messages are kept; the
    omitted middle is replaced by a placeholder noting how many
    messages were dropped.  A single message larger than the remaining
    budget is truncated (with a marker) rather than dropped.  The
    returned content total never exceeds ``max_chars`` and the input
    is not mutated.
    """
    _validate_positive_int("max_chars", max_chars)
    copied = [dict(m) for m in messages]
    if not copied:
        return []
    total = sum(len(_content_text(m)) for m in copied)
    if total <= max_chars:
        return copied

    system = []
    rest = copied
    while rest and rest[0].get("role") == "system":
        system.append(rest[0])
        rest = rest[1:]

    # Reserve room for the placeholder at its widest (omitted count can
    # only shrink as recent messages are kept, never grow past len(rest)).
    placeholder_reserve = len(
        f"[compacted: {len(rest)} earlier message(s) omitted to fit "
        f"context budget]")
    system_chars = sum(len(_content_text(m)) for m in system)
    recent_budget = max_chars - system_chars - placeholder_reserve

    kept: list = []
    if recent_budget > 0 and rest:
        used = 0
        for message in reversed(rest):
            size = len(_content_text(message))
            if used + size <= recent_budget:
                kept.append(message)
                used += size
            elif not kept:
                # The most recent message alone overflows: keep it,
                # truncated, rather than losing the latest turn.
                trimmed = dict(message)
                trimmed["content"] = _truncate(
                    _content_text(message), recent_budget)
                kept.append(trimmed)
                break
            else:
                break
        kept.reverse()
    omitted = len(rest) - len(kept)

    if omitted == 0:
        # Only the system block overflowed; shrink it to fit.
        result = [dict(m) for m in system]
        overflow = sum(len(_content_text(m)) for m in result) \
            + sum(len(_content_text(m)) for m in kept) - max_chars
        for message in reversed(result):
            if overflow <= 0:
                break
            content = _content_text(message)
            cut = min(overflow, len(content))
            message["content"] = _truncate(content, len(content) - cut)
            overflow -= cut
        return result + kept

    placeholder = {
        "role": "system",
        "content": (f"[compacted: {omitted} earlier message(s) omitted "
                    f"to fit context budget]"),
    }
    if system_chars + len(placeholder["content"]) > max_chars:
        # Pathological: system + placeholder alone overflow.  Keep a
        # truncated system block plus the placeholder, nothing else.
        room = max(0, max_chars - len(placeholder["content"]))
        result = []
        for message in system:
            if room <= 0:
                break
            content = _content_text(message)
            trimmed = dict(message)
            trimmed["content"] = _truncate(content, room)
            room -= len(trimmed["content"])
            result.append(trimmed)
        if len(placeholder["content"]) > max_chars:
            placeholder["content"] = placeholder["content"][:max_chars]
            return [placeholder]
        return result + [placeholder]
    return system + [placeholder] + kept


class StructuredModelClient:
    """Budgeted JSON/text calls over a router or a direct backend.

    ``budget`` may be a :class:`JobBudget` (a fresh ledger is created),
    an existing :class:`BudgetLedger` (shared across clients/jobs), or
    None for the default budget.  ``routing`` overrides individual
    entries of :data:`DEFAULT_ROUTING`.  Model output is only ever
    parsed/validated here -- never executed.

    Preventive cost reservation (F8): ``model_prices_usd_per_1k_tokens``
    (per model) or ``price_per_1k_tokens_usd`` (fallback) price the
    estimated tokens; ``est_cost_per_call_usd`` is the configured
    per-call estimate used when no price is known.  Either estimate is
    reserved multiplied by ``cost_headroom_factor`` (>= 1).  With
    neither price nor estimate configured, each call reserves the
    whole remaining cost envelope (see module docstring).
    """

    def __init__(self, router_or_backend: Any,
                 budget: Optional[Any] = None,
                 routing: Optional[Mapping[str, str]] = None,
                 max_tokens_default: int = 1024,
                 est_cost_per_call_usd: Optional[float] = None,
                 model_prices_usd_per_1k_tokens:
                     Optional[Mapping[str, float]] = None,
                 price_per_1k_tokens_usd: Optional[float] = None,
                 cost_headroom_factor: float = 1.25) -> None:
        if not callable(getattr(router_or_backend, "chat", None)):
            raise TypeError("router_or_backend must provide a callable .chat")
        self._target = router_or_backend
        self._is_router = isinstance(router_or_backend, InferenceRouter)
        if budget is None:
            budget = JobBudget()
        self.ledger = budget if isinstance(budget, BudgetLedger) \
            else BudgetLedger(budget)
        self.routing = dict(DEFAULT_ROUTING)
        if routing is not None:
            for role, model in routing.items():
                if not isinstance(role, str) or not role.strip() \
                        or not isinstance(model, str) or not model.strip():
                    raise ValueError(
                        "routing must map non-empty role strings to "
                        "non-empty model strings")
                self.routing[role] = model
        self.max_tokens_default = _validate_positive_int(
            "max_tokens_default", max_tokens_default)
        self.est_cost_per_call_usd = (
            None if est_cost_per_call_usd is None else
            _validate_positive_number(
                "est_cost_per_call_usd", est_cost_per_call_usd))
        self.price_per_1k_tokens_usd = (
            None if price_per_1k_tokens_usd is None else
            _validate_positive_number(
                "price_per_1k_tokens_usd", price_per_1k_tokens_usd))
        self.model_prices_usd_per_1k_tokens = {}
        for model, price in (model_prices_usd_per_1k_tokens or {}).items():
            if not isinstance(model, str) or not model.strip():
                raise ValueError(
                    "model_prices_usd_per_1k_tokens keys must be "
                    "non-empty model strings")
            self.model_prices_usd_per_1k_tokens[model] = \
                _validate_positive_number(
                    f"price for {model!r}", price)
        if isinstance(cost_headroom_factor, bool) \
                or not isinstance(cost_headroom_factor, (int, float)) \
                or not math.isfinite(cost_headroom_factor) \
                or cost_headroom_factor < 1.0:
            raise ValueError(
                "cost_headroom_factor must be a finite number >= 1.0, "
                f"got {cost_headroom_factor!r}")
        self.cost_headroom_factor = float(cost_headroom_factor)
        # Per-call router overrides run on a clone (see
        # _router_clone); no shared-state lock is needed.

    @property
    def budget(self) -> JobBudget:
        return self.ledger.budget

    def budget_snapshot(self) -> dict:
        return self.ledger.snapshot()

    def seed_job_spend(self, *, calls: int, tokens: int, cost_usd: float,
                       budget: Optional[JobBudget] = None) -> bool:
        """Seed prior job spend into a fresh ledger (resume path)."""
        return self.ledger.seed_prior_spend(
            calls=calls, tokens=tokens, cost_usd=cost_usd, budget=budget)

    def model_for(self, role: str) -> Optional[str]:
        """Routed model for ``role`` (unknown roles use ``generation``)."""
        return self.routing.get(role, self.routing.get("generation"))

    def configured_assignment(self, role: str) -> Optional[dict]:
        """Effective configured {provider, model, pinned} for ``role``.

        For an :class:`InferenceRouter` target this is the router's
        assignment (human pin wins); for a direct backend it is this
        client's routed model with no provider name.  None when the
        router has no assignment for the role.
        """
        if self._is_router:
            try:
                assignment = self._target.route(role)
            except Exception:  # noqa: BLE001 -- unknown role
                return None
            return {"provider": assignment.provider,
                    "model": assignment.model,
                    "pinned": self._target.is_pinned(role)}
        return {"provider": None, "model": self.model_for(role),
                "pinned": False}

    def _estimate_cost(self, model: Optional[str],
                       estimated_tokens: int) -> tuple:
        """(reservation_usd, base_estimate_usd|None, source) for a call.

        Priced/configured estimates reserve ``base * headroom``; with
        no estimate basis the reservation is the whole remaining cost
        envelope.  Raises BudgetExceededError when nothing remains.
        The ledger re-checks atomically at reserve time, so a stale
        remaining-envelope snapshot can only cause a denial, never an
        overshoot.
        """
        price = self.model_prices_usd_per_1k_tokens.get(model or "")
        if price is None:
            price = self.price_per_1k_tokens_usd
        if price is not None:
            base = estimated_tokens / 1000.0 * price
            return base * self.cost_headroom_factor, base, "priced"
        if self.est_cost_per_call_usd is not None:
            base = self.est_cost_per_call_usd
            return base * self.cost_headroom_factor, base, "configured"
        remaining = self.ledger.snapshot()["remaining_cost_usd"]
        if remaining <= 0:
            raise BudgetExceededError(
                "job cost budget exhausted: no remaining cost envelope "
                f"(cap ${self.ledger.budget.max_cost_usd:.6f})")
        return remaining, None, "remaining_envelope"

    # -- internals ----------------------------------------------------------
    @staticmethod
    def _prepare(role: Any, messages: Any, max_tokens: Any,
                 default_max_tokens: int) -> tuple:
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role must be a non-empty string")
        if isinstance(messages, (str, bytes)) \
                or not isinstance(messages, Sequence) or not messages:
            raise ValueError("messages must be a non-empty sequence of mappings")
        prepared = []
        for message in messages:
            if not isinstance(message, Mapping):
                raise ValueError("each message must be a mapping")
            prepared.append(dict(message))
        if max_tokens is None:
            max_tokens = default_max_tokens
        _validate_positive_int("max_tokens", max_tokens)
        return role, prepared, max_tokens

    @staticmethod
    def _estimate_tokens(messages: Sequence[Mapping[str, Any]],
                         max_tokens: int) -> int:
        chars = sum(len(_content_text(m)) for m in messages)
        return int(math.ceil(chars / 4)) + max_tokens

    async def _call_once(self, role: str, messages: list,
                         max_tokens: int,
                         model_override: Optional[str] = None,
                         provider_override: Optional[str] = None,
                         disable_fallback: bool = False) -> dict:
        """One budgeted backend call; returns content/model/usage/cost.

        ``model_override``/``provider_override`` execute a specific
        model (active adaptive routing).  A human pin on an
        InferenceRouter target beats the override; an override naming
        an unregistered provider fails before any budget is reserved,
        with the provider error as ``__cause__`` so callers can apply
        a recorded fallback to the configured model.
        """
        configured = self.configured_assignment(role) or {}
        pinned = bool(configured.get("pinned"))
        requested_model = self.model_for(role)
        override_applied = False
        if model_override and not pinned:
            requested_model = model_override
            override_applied = True
        elif pinned:
            requested_model = configured.get("model") or requested_model
        if override_applied and self._is_router and provider_override \
                and provider_override not in self._target.backends:
            raise ModelOutputError(
                f"model call failed for role {role!r}: provider "
                f"{provider_override!r} is not registered") from \
                InferenceUnavailable(
                    f"no inference backend registered as "
                    f"{provider_override!r}")
        estimated_tokens = self._estimate_tokens(messages, max_tokens)
        # BudgetExceededError propagates unwrapped: it is a stop signal,
        # not a model failure, and no backend call was made.  The cost
        # reservation (estimate + headroom, or the whole remaining
        # envelope when unpriced) is held atomically by the ledger, so
        # concurrent calls sharing it cannot jointly overshoot the cap
        # preventively (F8).
        reserve_cost, base_estimate, estimate_source = self._estimate_cost(
            requested_model, estimated_tokens)
        reservation_id = self.ledger.reserve(
            estimated_tokens, estimated_cost=reserve_cost)
        try:
            if self._is_router and override_applied:
                result = await self._router_override_call(
                    role, messages, max_tokens, requested_model,
                    provider_override, configured,
                    disable_fallback=disable_fallback)
            elif self._is_router:
                # Router assignments/pins decide the model; chat() takes
                # no model= and a pin must beat this client's routing.
                # When fallback is disabled (hard privacy constraint),
                # call through a clone with the fallback stripped so an
                # unchecked fallback target never sees the payload.
                target = (self._router_clone(role, disable_fallback=True)
                          if disable_fallback else self._target)
                result = target.chat(
                    messages, role=role, max_tokens=max_tokens)
                if inspect.isawaitable(result):
                    result = await result
            else:
                result = self._target.chat(
                    messages, role=role, model=requested_model,
                    max_tokens=max_tokens)
                if inspect.isawaitable(result):
                    result = await result
        except BaseException as exc:
            # The call was attempted and counts; with no usage reported
            # nothing token/cost-wise is settled (reservation released).
            self.ledger.settle(reservation_id, {}, cost=0.0)
            if isinstance(exc, Exception):
                raise ModelOutputError(
                    f"model call failed for role {role!r}: "
                    f"{type(exc).__name__}: {exc}") from exc
            raise
        if not isinstance(result, Mapping):
            self.ledger.settle(reservation_id, {}, cost=0.0)
            raise ModelOutputError(
                f"model call for role {role!r} returned "
                f"{type(result).__name__}, expected dict")
        usage = result.get("usage")
        usage = dict(usage) if isinstance(usage, Mapping) else {}
        # Sanitise before settling: malformed provider usage must not
        # lose an otherwise usable response or corrupt the ledger.
        try:
            tokens = _usage_tokens(usage)
        except ValueError:
            tokens = 0
        cost = None
        for candidate in (result.get("cost"), result.get("cost_usd")):
            if isinstance(candidate, (int, float)) \
                    and not isinstance(candidate, bool) \
                    and math.isfinite(candidate) and candidate >= 0:
                cost = float(candidate)
                break
        if cost is None:
            try:
                cost = _usage_cost(usage)
            except ValueError:
                cost = None
        # Settlement releases the unused reservation.  Unreported cost
        # settles at the base estimate when one exists (conservative;
        # headroom is released); with no estimate basis it settles at
        # 0 -- residual provider variance, see module docstring.
        cost_usd = cost if cost is not None else (
            base_estimate if base_estimate is not None else 0.0)
        self.ledger.settle(reservation_id, {"total_tokens": tokens},
                           cost=cost_usd)
        content = result.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = str(content)
        metadata = result.get("metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        return {
            "content": content,
            "model": result.get("model") or requested_model,
            "requested_model": requested_model,
            "provider": metadata.get("provider") or (
                provider_override if override_applied else
                configured.get("provider")),
            "fallback_used": bool(metadata.get("fallback_used")),
            "primary_error": metadata.get("primary_error"),
            "pinned": pinned,
            "override_applied": override_applied,
            "usage": usage,
            "cost_usd": cost_usd,
            "cost_reserved_usd": reserve_cost,
            "cost_estimate_source": estimate_source,
        }

    def _router_clone(self, role: str, *,
                      provider: Optional[str] = None,
                      model: Optional[str] = None,
                      disable_fallback: bool = False) -> Any:
        """Shallow clone of the shared InferenceRouter for one call.

        The clone shares backends/budget hook but owns its
        assignments/pins dicts, so a per-call override (or fallback
        strip) never mutates shared router state: concurrent jobs
        with different clients over one router cannot observe or
        clobber each other's override (the previous swap-under-
        per-client-lock raced across clients).  No lock needed.
        """
        clone = copy.copy(self._target)
        clone.assignments = dict(self._target.assignments)
        pins = getattr(self._target, "_pins", None)
        if isinstance(pins, dict):
            clone._pins = dict(pins)
        if model is not None:
            original = clone.assignments.get(role)
            clone.assign(ModelAssignment(
                role=role,
                provider=provider or (original.provider if original
                                      else ""),
                model=model,
                # An explicitly chosen model must not silently fall
                # back to an unchecked target; callers that want a
                # fallback do a checked retry themselves.  Preserve
                # the configured fallback only when not disabled.
                fallback_provider=(None if disable_fallback else
                                   (original.fallback_provider
                                    if original else None)),
                fallback_model=(None if disable_fallback else
                                (original.fallback_model
                                 if original else None))))
        elif disable_fallback:
            original = clone.assignments.get(role)
            if original is not None:
                clone.assign(ModelAssignment(
                    role=role, provider=original.provider,
                    model=original.model,
                    fallback_provider=None, fallback_model=None))
            pinned = clone._pins.get(role) \
                if isinstance(getattr(clone, "_pins", None), dict) else None
            if pinned is not None:
                clone._pins[role] = ModelAssignment(
                    role=role, provider=pinned.provider,
                    model=pinned.model,
                    fallback_provider=None, fallback_model=None)
        return clone

    async def _router_override_call(self, role: str, messages: list,
                                    max_tokens: int, model: str,
                                    provider: Optional[str],
                                    configured: Mapping[str, Any],
                                    disable_fallback: bool = False) -> Any:
        """Execute ``model`` through a clone of the InferenceRouter.

        ``InferenceRouter.chat`` takes no ``model=``; the clone's
        role assignment is the override, shared state is untouched.
        Callers must have already refused pinned roles.
        """
        clone = self._router_clone(
            role, provider=provider or configured.get("provider"),
            model=model, disable_fallback=disable_fallback)
        result = clone.chat(messages, role=role, max_tokens=max_tokens)
        if inspect.isawaitable(result):
            result = await result
        return result

    @staticmethod
    def _aggregate(attempts: list) -> dict:
        usage: dict = {}
        for attempt in attempts:
            for key, value in attempt["usage"].items():
                if isinstance(value, (int, float)) \
                        and not isinstance(value, bool) \
                        and math.isfinite(value):
                    usage[key] = usage.get(key, 0) + value
        return {
            "model": attempts[-1]["model"],
            "requested_model": attempts[-1]["requested_model"],
            "provider": attempts[-1].get("provider"),
            "fallback_used": any(a.get("fallback_used")
                                 for a in attempts),
            "primary_error": next(
                (a.get("primary_error") for a in attempts
                 if a.get("primary_error")), None),
            "pinned": attempts[-1].get("pinned", False),
            "override_applied": attempts[-1].get("override_applied",
                                                 False),
            "usage": usage,
            "cost_usd": sum(a["cost_usd"] for a in attempts),
            "cost_reserved_usd": sum(
                a.get("cost_reserved_usd", 0.0) for a in attempts),
            "attempts": len(attempts),
            "repaired": len(attempts) > 1,
        }

    # -- public API ---------------------------------------------------------
    async def call_text(self, role: str,
                        messages: Sequence[Mapping[str, Any]], *,
                        max_tokens: Optional[int] = None,
                        model_override: Optional[str] = None,
                        provider_override: Optional[str] = None,
                        disable_fallback: bool = False) -> dict:
        """One budgeted text call: ``{text, content, model, usage, ...}``."""
        role, prepared, max_tokens = self._prepare(
            role, messages, max_tokens, self.max_tokens_default)
        attempt = await self._call_once(
            role, prepared, max_tokens, model_override=model_override,
            provider_override=provider_override,
            disable_fallback=disable_fallback)
        result = {"text": attempt["content"], "content": attempt["content"]}
        result.update(self._aggregate([attempt]))
        return result

    async def call_json(self, role: str,
                        messages: Sequence[Mapping[str, Any]], *,
                        validator: Optional[Callable[[Any], Any]] = None,
                        max_tokens: Optional[int] = None,
                        repair_attempts: int = 1,
                        model_override: Optional[str] = None,
                        provider_override: Optional[str] = None,
                        disable_fallback: bool = False) -> dict:
        """One budgeted JSON call with bounded repair.

        Returns ``{data, model, requested_model, usage, cost_usd,
        attempts, repaired}`` where usage/cost are summed over all
        attempts.  ``validator(data)`` fails the attempt by returning
        ``False`` or raising; any other return value passes.  Malformed
        JSON or validator failure feeds the error back for up to
        ``repair_attempts`` extra calls (each budgeted), then raises
        :class:`ModelOutputError`.  :class:`BudgetExceededError` is
        never wrapped.
        """
        role, prepared, max_tokens = self._prepare(
            role, messages, max_tokens, self.max_tokens_default)
        if isinstance(repair_attempts, bool) \
                or not isinstance(repair_attempts, int) or repair_attempts < 0:
            raise ValueError("repair_attempts must be a non-negative int")
        if validator is not None and not callable(validator):
            raise ValueError("validator must be callable or None")

        attempts: list = []
        current = prepared
        last_error = "no attempt made"
        for _ in range(1 + repair_attempts):
            attempt = await self._call_once(
                role, current, max_tokens, model_override=model_override,
                provider_override=provider_override,
                disable_fallback=disable_fallback)
            attempts.append(attempt)
            data = extract_json(attempt["content"])
            if data is None:
                last_error = ("response did not contain a valid JSON "
                              "object or array")
            elif validator is not None:
                try:
                    verdict = validator(data)
                except Exception as exc:  # noqa: BLE001 -- validator boundary
                    last_error = (f"validator rejected the JSON: "
                                  f"{type(exc).__name__}: {exc}")
                else:
                    if verdict is False:
                        last_error = "validator rejected the JSON"
                    else:
                        result = {"data": data}
                        result.update(self._aggregate(attempts))
                        return result
            else:
                result = {"data": data}
                result.update(self._aggregate(attempts))
                return result
            current = prepared + [
                {"role": "assistant",
                 "content": _truncate(attempt["content"], 4000)},
                {"role": "user",
                 "content": (f"Your previous response was invalid: "
                             f"{last_error}. Reply with ONLY a valid JSON "
                             f"object or array, with no prose and no code "
                             f"fences.")},
            ]
        raise ModelOutputError(
            f"model did not produce valid JSON for role {role!r} after "
            f"{len(attempts)} attempt(s): {last_error}")


__all__ = [
    "ModelOutputError",
    "BudgetExceededError",
    "JobBudget",
    "BudgetLedger",
    "DEFAULT_ROUTING",
    "extract_json",
    "compact_messages",
    "StructuredModelClient",
]
