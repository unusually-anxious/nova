"""Structured model client + per-job budget ledger (v1.2 Phase 3).

The coding loop talks to models only through here.  Responsibilities:

- **Budget first.**  Every attempt (including JSON repair attempts)
  reserves against a :class:`BudgetLedger` before the call and settles
  with the provider-reported usage/cost afterwards.  Calls are counted
  at reserve time, so concurrent attempts cannot overshoot the call cap;
  token/cost overage from a call that ran long is recorded raw and
  blocks further reserves.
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

import inspect
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from ..core.inference_backend import InferenceRouter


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
    """

    def __init__(self, router_or_backend: Any,
                 budget: Optional[Any] = None,
                 routing: Optional[Mapping[str, str]] = None,
                 max_tokens_default: int = 1024) -> None:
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

    @property
    def budget(self) -> JobBudget:
        return self.ledger.budget

    def budget_snapshot(self) -> dict:
        return self.ledger.snapshot()

    def model_for(self, role: str) -> Optional[str]:
        """Routed model for ``role`` (unknown roles use ``generation``)."""
        return self.routing.get(role, self.routing.get("generation"))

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
                         max_tokens: int) -> dict:
        """One budgeted backend call; returns content/model/usage/cost."""
        requested_model = self.model_for(role)
        # BudgetExceededError propagates unwrapped: it is a stop signal,
        # not a model failure, and no backend call was made.
        reservation_id = self.ledger.reserve(
            self._estimate_tokens(messages, max_tokens), estimated_cost=0.0)
        try:
            if self._is_router:
                # Router assignments/pins decide the model; chat() takes
                # no model= and a pin must beat this client's routing.
                result = self._target.chat(
                    messages, role=role, max_tokens=max_tokens)
            else:
                result = self._target.chat(
                    messages, role=role, model=requested_model,
                    max_tokens=max_tokens)
            if inspect.isawaitable(result):
                result = await result
        except BaseException as exc:
            # The call was attempted and counts; with no usage reported
            # nothing token/cost-wise is settled.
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
        cost_usd = 0.0 if cost is None else cost
        self.ledger.settle(reservation_id, {"total_tokens": tokens},
                           cost=cost_usd)
        content = result.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = str(content)
        return {
            "content": content,
            "model": result.get("model") or requested_model,
            "requested_model": requested_model,
            "usage": usage,
            "cost_usd": cost_usd,
        }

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
            "usage": usage,
            "cost_usd": sum(a["cost_usd"] for a in attempts),
            "attempts": len(attempts),
            "repaired": len(attempts) > 1,
        }

    # -- public API ---------------------------------------------------------
    async def call_text(self, role: str,
                        messages: Sequence[Mapping[str, Any]], *,
                        max_tokens: Optional[int] = None) -> dict:
        """One budgeted text call: ``{text, content, model, usage, ...}``."""
        role, prepared, max_tokens = self._prepare(
            role, messages, max_tokens, self.max_tokens_default)
        attempt = await self._call_once(role, prepared, max_tokens)
        result = {"text": attempt["content"], "content": attempt["content"]}
        result.update(self._aggregate([attempt]))
        return result

    async def call_json(self, role: str,
                        messages: Sequence[Mapping[str, Any]], *,
                        validator: Optional[Callable[[Any], Any]] = None,
                        max_tokens: Optional[int] = None,
                        repair_attempts: int = 1) -> dict:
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
            attempt = await self._call_once(role, current, max_tokens)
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
