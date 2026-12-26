"""Cooperative cancellation for active operations (v1.1 requirement 1).

Emergency stop must distinguish:
- work interrupted *before* any external effect (safe to mark cancelled), from
- work whose handler had already started an effect, where an external
  effect may already have occurred (must go to verify-first / needs_review,
  never be blindly marked cancelled).

Handlers opt in by declaring a ``cancellation_token`` parameter. The contract
for such *cooperative* handlers is explicit and observable through the token:

1. Call ``token.checkpoint()`` (or ``mark_no_effect()`` +
   ``raise_if_cancelled()``) at safe points before any effect.
2. Call ``token.mark_effect_started()`` immediately before the first
   irreversible/external effect. Once marked, the effect flag can never be
   cleared by ``mark_no_effect()``.

Declaring the token alone is *not* proof of no effect: a handler that
never checkpoints (``checkpoint()``/``mark_no_effect()``) and never marks
an effect is treated exactly like a non-cooperative handler once started
(effect may have occurred -> interrupted/verify-first). Only an explicit
no-effect confirmation makes cancellation clean, and only until
``mark_effect_started()``. A handler that performs an effect after a
checkpoint without marking it violates this contract. Handlers that do not accept a token are non-cooperative: once
started, an effect may have occurred, so cancellation is interrupted /
verify-first. The registry additionally marks the effect boundary itself for
MCP dispatch (see ``ToolRegistry._run``), because the MCP handler cannot mark
the exact send point from inside ``tools.py``'s ownership boundary.
"""

from __future__ import annotations

import datetime as _dt
import threading


class OperationCancelled(Exception):
    """Raised by cooperative handlers when cancellation is observed."""

    def __init__(self, message: str = "operation cancelled", *,
                 effect_may_have_occurred: bool = True) -> None:
        super().__init__(message)
        self.effect_may_have_occurred = effect_may_have_occurred


class CancellationToken:
    """Thread-safe cancellation signal shared with one active operation."""

    def __init__(self, op_id: str = "") -> None:
        self.op_id = op_id
        self._event = threading.Event()
        self._lock = threading.Lock()
        self.reason: str | None = None
        self.cancelled_at: str | None = None
        self._handler_started = False
        self._effect_started = False
        self._no_effect_confirmed = False
        self._cooperative = False
        self._handler_finished = False

    # -- registry side -----------------------------------------------------
    def cancel(self, reason: str = "emergency stop") -> bool:
        """Request cancellation. Returns True if this call newly cancelled."""
        with self._lock:
            if self._event.is_set():
                return False
            self.reason = reason
            self.cancelled_at = _dt.datetime.now(_dt.timezone.utc).isoformat(
                timespec="seconds")
            self._event.set()
            return True

    def mark_handler_started(self, *, cooperative: bool = False) -> None:
        with self._lock:
            self._handler_started = True
            if cooperative:
                self._cooperative = True

    def mark_handler_finished(self) -> None:
        with self._lock:
            self._handler_finished = True

    # -- handler side --------------------------------------------------------
    def mark_effect_started(self) -> None:
        """Call immediately before an irreversible/external effect."""
        with self._lock:
            self._effect_started = True
            self._no_effect_confirmed = False

    def mark_no_effect(self) -> None:
        """Confirm no external effect has occurred (safe clean cancellation).

        A no-op once an effect has started: the effect flag is sticky.
        """
        with self._lock:
            if not self._effect_started:
                self._no_effect_confirmed = True

    def checkpoint(self) -> None:
        """Mark no-effect-so-far and raise if cancellation was requested."""
        self.mark_no_effect()
        self.raise_if_cancelled()

    # -- inspection ----------------------------------------------------------
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def handler_started(self) -> bool:
        with self._lock:
            return self._handler_started

    @property
    def handler_finished(self) -> bool:
        with self._lock:
            return self._handler_finished

    @property
    def cooperative(self) -> bool:
        with self._lock:
            return self._cooperative

    @property
    def effect_started(self) -> bool:
        with self._lock:
            return self._effect_started

    @property
    def no_effect_confirmed(self) -> bool:
        with self._lock:
            return self._no_effect_confirmed and not self._effect_started

    @property
    def effect_may_have_occurred(self) -> bool:
        with self._lock:
            if self._effect_started:
                return True
            if self._no_effect_confirmed:
                return False
            # No explicit no-effect confirmation: started handlers are
            # assumed effect-capable whether or not they declared the
            # token. (Previously cooperative=True alone implied clean
            # cancellation, so a handler that ignored its token and
            # performed an unmarked effect was recorded cancelled.)
            return self._handler_started

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise OperationCancelled(
                f"cancelled: {self.reason or 'requested'}",
                effect_may_have_occurred=self.effect_may_have_occurred,
            )

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)
