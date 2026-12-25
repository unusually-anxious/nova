"""Cooperative cancellation for active operations (v1.1 requirement 1).

Emergency stop must distinguish:
- work interrupted *before* any external effect (safe to mark cancelled), from
- work whose handler had already started, where an external effect may
  already have occurred (must go to verify-first / needs_review, never be
  blindly marked cancelled).

Handlers opt in by declaring a ``cancellation_token`` parameter. They should
call ``token.raise_if_cancelled()`` at safe checkpoints *before* performing
external effects, and ``token.mark_effect_started()`` immediately before an
effect that cannot be undone. If a handler raises :class:`OperationCancelled`
with ``effect_may_have_occurred=False`` the registry records a clean
cancellation; otherwise the operation escalates to ``needs_review``.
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

    def mark_handler_started(self) -> None:
        with self._lock:
            self._handler_started = True

    # -- handler side --------------------------------------------------------
    def mark_effect_started(self) -> None:
        """Call immediately before an irreversible/external effect."""
        with self._lock:
            self._effect_started = True
            self._no_effect_confirmed = False

    def mark_no_effect(self) -> None:
        """Confirm no external effect has occurred (safe clean cancellation)."""
        with self._lock:
            self._no_effect_confirmed = True

    # -- inspection ----------------------------------------------------------
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def handler_started(self) -> bool:
        with self._lock:
            return self._handler_started

    @property
    def effect_may_have_occurred(self) -> bool:
        with self._lock:
            if self._no_effect_confirmed and not self._effect_started:
                return False
            return self._handler_started or self._effect_started

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise OperationCancelled(
                f"cancelled: {self.reason or 'requested'}",
                effect_may_have_occurred=self.effect_may_have_occurred,
            )

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)
