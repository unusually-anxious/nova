"""Model Inference Backend layer interface (v1.2 Phase 1, blueprint 3.3).

Layer (c) owns generation and nothing else.  It is independently
configurable/replaceable from the Linux Compute Backend (blueprint 3.4):
swapping a provider/model assignment is config-only and must not require
touching compute configuration, rebuilding a Linux environment, or
migrating a workspace.  Nothing here executes code or calls tools; model
output is untrusted data until Core schema-validates it.

Routing *decisions* are Core policy.  This module provides the mechanics:
per-role assignments, human pins (pins always beat policy), announced
fallbacks (never silent quality collapse), and a budget hook -- Core
enforces budgets, the router merely refuses when the hook denies.
The backend reports usage; Core accounts and stops.
"""
from __future__ import annotations

import abc
import inspect
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

# Roles named by blueprint 3.3.  Free-form role strings are also accepted
# (projects may add roles); this tuple is the documented default set.
ROLES = ("generation", "coding", "reasoning", "planning", "debugging",
         "review", "triage", "routing")


class InferenceError(RuntimeError):
    """Base error for the inference layer."""


class InferenceUnavailable(InferenceError):
    """No backend (primary or fallback) could serve the request."""


class BudgetDenied(InferenceError):
    """Core's budget hook denied the call before it was made."""


class UnknownRole(InferenceError, KeyError):
    """No assignment (and no pin) exists for the requested role."""


@dataclass(frozen=True)
class ModelAssignment:
    """Config for one role: provider (backend name) + model, plus fallback.

    ``fallback_provider``/``fallback_model`` describe the announced
    degradation path.  Either may be None: a None fallback provider means
    "same backend, fallback model"; both None means no fallback.
    """
    role: str
    provider: str
    model: str
    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("role", "provider", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"ModelAssignment.{name} must be a non-empty string")
        for name in ("fallback_provider", "fallback_model"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"ModelAssignment.{name} must be None or non-empty")

    @property
    def has_fallback(self) -> bool:
        return bool(self.fallback_provider or self.fallback_model)

    @property
    def fallback_target(self) -> Optional[tuple]:
        """(provider, model) for the fallback, or None if unconfigured."""
        if not self.has_fallback:
            return None
        return (self.fallback_provider or self.provider,
                self.fallback_model or self.model)

    def to_dict(self) -> dict:
        return {"role": self.role, "provider": self.provider,
                "model": self.model,
                "fallback_provider": self.fallback_provider,
                "fallback_model": self.fallback_model}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelAssignment":
        return cls(role=data["role"], provider=data["provider"],
                   model=data["model"],
                   fallback_provider=data.get("fallback_provider"),
                   fallback_model=data.get("fallback_model"))


class InferenceBackend(abc.ABC):
    """One provider behind the provider-independent interface.

    Implementations declare ``name`` and a ``capabilities`` dict (context
    window, tool-calling reliability, JSON mode, cost hints, ...); Core
    never assumes a capability that was not declared (blueprint 3.4).
    """

    name: str = "abstract"

    def __init__(self, name: Optional[str] = None,
                 capabilities: Optional[Mapping[str, Any]] = None) -> None:
        if name is not None:
            self.name = name
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("backend name must be a non-empty string")
        self.capabilities: dict = dict(capabilities or {})

    @abc.abstractmethod
    async def chat(self, messages: Sequence[Mapping[str, Any]], *,
                   role: str = "generation",
                   model: Optional[str] = None,
                   max_tokens: Optional[int] = None,
                   **kwargs: Any) -> dict:
        """One completion.

        Returns a dict with at least ``content`` (str), ``model`` (the
        model that actually served the call) and ``usage`` (dict with
        token counts when known).  Extra keys (tool_calls, finish, ...)
        pass through untouched.
        """
        raise NotImplementedError


class FakeInferenceBackend(InferenceBackend):
    """Scripted backend for tests/offline work.  No network, no spend.

    ``replies`` is a list of strings or dicts consumed in order; an
    Exception instance in the list is raised instead.  When the script is
    exhausted, ``default_reply`` is returned (or InferenceUnavailable if
    it is None).  Every call is recorded in ``calls``.
    """

    def __init__(self, name: str = "fake", replies: Optional[Sequence[Any]] = None,
                 *, default_reply: Optional[str] = "fake reply",
                 model: str = "fake-model",
                 capabilities: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(name, capabilities or {"fake": True, "json_mode": True})
        self._replies = list(replies or [])
        self.default_reply = default_reply
        self.model = model
        self.calls: list = []

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kwargs):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "role": role, "model": model,
                           "max_tokens": max_tokens, "kwargs": dict(kwargs)})
        if self._replies:
            item = self._replies.pop(0)
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, dict):
                result = dict(item)
                result.setdefault("content", "")
                result.setdefault("model", model or self.model)
                result.setdefault("usage", {"prompt_tokens": 0,
                                            "completion_tokens": 0,
                                            "total_tokens": 0})
                return result
            content = str(item)
        elif self.default_reply is not None:
            content = self.default_reply
        else:
            raise InferenceUnavailable(f"{self.name}: script exhausted")
        prompt = sum(len(str(m.get("content", ""))) for m in messages)
        return {"content": content, "model": model or self.model,
                "usage": {"prompt_tokens": prompt,
                          "completion_tokens": len(content),
                          "total_tokens": prompt + len(content)}}


class ModelManagerBackend(InferenceBackend):
    """Adapter wrapping an existing ModelManager without changing it.

    Duck-typed: anything with an async ``chat(messages, *, model=...,
    max_tokens=..., **kwargs) -> dict`` works (nova.core.model_manager.
    ModelManager is the real one).  The manager keeps its own primary/
    fallback model behaviour and budget accounting; this adapter only
    translates the layer interface.  ``role`` is accepted for interface
    parity and recorded in result metadata, not forwarded (ModelManager
    has no role concept).
    """

    def __init__(self, manager: Any, name: str = "model-manager",
                 capabilities: Optional[Mapping[str, Any]] = None) -> None:
        if not callable(getattr(manager, "chat", None)):
            raise TypeError("manager must provide a callable .chat")
        super().__init__(name, capabilities or {"adapter": "ModelManager"})
        self.manager = manager

    async def chat(self, messages, *, role="generation", model=None,
                   max_tokens=None, **kwargs):
        result = self.manager.chat(list(messages), model=model,
                                   max_tokens=max_tokens, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, dict):
            raise InferenceError(
                f"{self.name}: manager returned {type(result).__name__}, expected dict")
        out = dict(result)
        out.setdefault("content", "")
        out.setdefault("model", model or "unknown")
        out.setdefault("usage", {})
        return out


# Budget hook: called before each attempt with a context dict
# {role, provider, model, max_tokens, attempt, fallback}.  Return True to
# allow, False (or a denial-reason string) to refuse.  May be sync or async.
BudgetHook = Callable[[dict], Union[bool, str, Awaitable[Union[bool, str]]]]


@dataclass
class InferenceRouter:
    """Holds assignments + backends and routes chat calls by role.

    - ``route(role)`` resolves the effective assignment (pin wins).
    - ``chat(...)`` tries the primary, then the configured fallback on
      error.  A fallback is *announced* in ``result["metadata"]``
      (``fallback_used``, ``primary_error``, provider/model actually
      used) -- never silent.
    - Human pins (``pin(role, provider, model)``) always beat assignments
      and disable fallback unless ``allow_fallback=True``: a pin is a
      human instruction, not a hint.
    - ``budget_hook`` is consulted before every attempt; denial raises
      BudgetDenied and no backend is called for that attempt.
    """
    backends: dict = field(default_factory=dict)
    assignments: dict = field(default_factory=dict)
    budget_hook: Optional[BudgetHook] = None
    _pins: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        # Accept lists as a convenience; store dicts keyed by name/role.
        if isinstance(self.backends, (list, tuple)):
            self.backends = {b.name: b for b in self.backends}
        else:
            self.backends = dict(self.backends)
        if isinstance(self.assignments, (list, tuple)):
            self.assignments = {a.role: a for a in self.assignments}
        else:
            self.assignments = dict(self.assignments)
        for key, backend in self.backends.items():
            if not isinstance(backend, InferenceBackend):
                raise TypeError(f"backend {key!r} is not an InferenceBackend")
        for key, assignment in self.assignments.items():
            if not isinstance(assignment, ModelAssignment):
                raise TypeError(f"assignment {key!r} is not a ModelAssignment")

    # -- configuration ---------------------------------------------------
    def add_backend(self, backend: InferenceBackend) -> None:
        if not isinstance(backend, InferenceBackend):
            raise TypeError("backend must be an InferenceBackend")
        self.backends[backend.name] = backend

    def assign(self, assignment: ModelAssignment) -> None:
        if not isinstance(assignment, ModelAssignment):
            raise TypeError("assignment must be a ModelAssignment")
        self.assignments[assignment.role] = assignment

    def pin(self, role: str, provider: str, model: str, *,
            allow_fallback: bool = False) -> ModelAssignment:
        """Human override: beats assignment/policy until unpinned."""
        base = self.assignments.get(role)
        pinned = ModelAssignment(
            role=role, provider=provider, model=model,
            fallback_provider=(base.fallback_provider if base and allow_fallback else None),
            fallback_model=(base.fallback_model if base and allow_fallback else None))
        self._pins[role] = pinned
        return pinned

    def unpin(self, role: str) -> bool:
        return self._pins.pop(role, None) is not None

    def is_pinned(self, role: str) -> bool:
        return role in self._pins

    # -- routing -----------------------------------------------------------
    def route(self, role: str = "generation") -> ModelAssignment:
        """Effective assignment for ``role`` (pin wins over assignment)."""
        if role in self._pins:
            return self._pins[role]
        try:
            return self.assignments[role]
        except KeyError:
            raise UnknownRole(f"no model assignment for role {role!r}") from None

    def _backend(self, provider: str) -> InferenceBackend:
        try:
            return self.backends[provider]
        except KeyError:
            raise InferenceUnavailable(
                f"no inference backend registered as {provider!r}") from None

    async def _check_budget(self, context: dict) -> None:
        if self.budget_hook is None:
            return
        verdict = self.budget_hook(dict(context))
        if inspect.isawaitable(verdict):
            verdict = await verdict
        if verdict is True:
            return
        reason = verdict if isinstance(verdict, str) and verdict else "budget hook denied"
        raise BudgetDenied(
            f"{reason} (role={context['role']} provider={context['provider']} "
            f"model={context['model']})")

    async def chat(self, messages: Sequence[Mapping[str, Any]], *,
                   role: str = "generation",
                   max_tokens: Optional[int] = None,
                   **kwargs: Any) -> dict:
        assignment = self.route(role)
        pinned = role in self._pins
        attempts = [(assignment.provider, assignment.model, False)]
        fallback = assignment.fallback_target
        if fallback and fallback != attempts[0][:2]:
            attempts.append((fallback[0], fallback[1], True))

        errors: list = []
        for index, (provider, model, is_fallback) in enumerate(attempts):
            await self._check_budget({
                "role": role, "provider": provider, "model": model,
                "max_tokens": max_tokens, "attempt": index + 1,
                "fallback": is_fallback, "pinned": pinned})
            backend = self._backend(provider)
            try:
                result = await backend.chat(messages, role=role, model=model,
                                            max_tokens=max_tokens, **kwargs)
            except Exception as exc:  # noqa: BLE001 -- fallback policy boundary
                errors.append({"provider": provider, "model": model,
                               "error": f"{type(exc).__name__}: {exc}"})
                continue
            if not isinstance(result, dict):
                errors.append({"provider": provider, "model": model,
                               "error": "backend returned non-dict result"})
                continue
            out = dict(result)
            out.setdefault("content", "")
            out.setdefault("model", model)
            out.setdefault("usage", {})
            metadata = dict(out.get("metadata") or {})
            metadata.update({
                "role": role,
                "provider": provider,
                "model": out["model"],
                "requested_provider": assignment.provider,
                "requested_model": assignment.model,
                "pinned": pinned,
                "fallback_used": is_fallback,
                "announced": True,
            })
            if is_fallback:
                # Announced degradation: the caller can always see that
                # the primary failed and what served instead.
                metadata["primary_error"] = errors[0]["error"] if errors else None
                metadata["degraded"] = True
            if errors:
                metadata["attempt_errors"] = list(errors)
            out["metadata"] = metadata
            return out
        raise InferenceUnavailable(
            f"all inference backends failed for role {role!r}: "
            + "; ".join(f"{e['provider']}/{e['model']}: {e['error']}"
                        for e in errors))

    # -- introspection -----------------------------------------------------
    def describe(self) -> dict:
        return {
            "backends": {name: dict(b.capabilities)
                         for name, b in sorted(self.backends.items())},
            "assignments": {role: a.to_dict()
                            for role, a in sorted(self.assignments.items())},
            "pins": {role: a.to_dict()
                     for role, a in sorted(self._pins.items())},
        }


def with_assignment(assignment: ModelAssignment, **changes: Any) -> ModelAssignment:
    """Config-only provider/model switch helper (returns a new assignment).

    Exists to make the replaceability contract explicit: switching
    provider/model produces a new ModelAssignment and touches nothing in
    compute configuration.
    """
    return replace(assignment, **changes)


__all__ = [
    "ROLES", "InferenceError", "InferenceUnavailable", "BudgetDenied",
    "UnknownRole", "ModelAssignment", "InferenceBackend",
    "FakeInferenceBackend", "ModelManagerBackend", "InferenceRouter",
    "BudgetHook", "with_assignment",
]
