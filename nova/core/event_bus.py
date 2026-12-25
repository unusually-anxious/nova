"""Publish/subscribe event bus with handler isolation.

Both sync and async handlers are supported, and BOTH are bounded by
``handler_timeout`` so one slow subscriber cannot block a publisher
indefinitely:

- async handlers are awaited with ``asyncio.wait_for``;
- sync handlers run in a worker thread (``asyncio.to_thread``), never
  inline on the event loop, so a blocking sync handler cannot stall
  the loop or the publisher. If it returns an awaitable, that awaitable
  is awaited within the same overall deadline.

Timeout semantics for sync handlers: ``publish`` stops waiting at the
deadline and logs a warning, but Python cannot kill the worker thread —
the handler keeps running in the background until it returns. Handlers
must therefore be thread-safe, must not assume they run on the event
loop thread (use ``loop.call_soon_threadsafe`` to touch loop state),
and should be short-lived; a permanently hung handler permanently
occupies one default-executor thread. Handler side-effect ordering
between subscribers is not guaranteed. Handler failures are logged,
never propagated to publishers or to sibling handlers.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
from collections import defaultdict
from typing import Any, Callable

logger = logging.getLogger(__name__)

Handler = Callable[[dict[str, Any]], Any]

DEFAULT_HANDLER_TIMEOUT_SECONDS = 5.0


def _is_async_handler(handler: Handler) -> bool:
    """True for coroutine functions and callable objects whose
    ``__call__`` is a coroutine function (``iscoroutinefunction`` alone
    misses the latter, and ``functools.partial`` wrappers are unwrapped
    by ``inspect``). Sync handlers returning awaitables are handled by
    the caller awaiting the result."""
    if inspect.iscoroutinefunction(handler):
        return True
    call = getattr(handler, "__call__", None)
    return call is not None and inspect.iscoroutinefunction(call)


class EventBus:
    def __init__(
        self, handler_timeout: float = DEFAULT_HANDLER_TIMEOUT_SECONDS,
    ) -> None:
        if (
            isinstance(handler_timeout, bool)
            or not isinstance(handler_timeout, (int, float))
            or not math.isfinite(float(handler_timeout))
            or handler_timeout <= 0
        ):
            raise ValueError("handler_timeout must be a finite number > 0")
        self.handler_timeout = float(handler_timeout)
        self._subs: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Handler) -> None:
        if not isinstance(topic, str) or not topic:
            raise ValueError("topic must be a non-empty string")
        if not callable(handler):
            raise ValueError("handler must be callable")
        self._subs[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Handler) -> None:
        """Remove one subscription; safe to call when not subscribed."""
        handlers = self._subs.get(topic)
        if not handlers:
            return
        try:
            handlers.remove(handler)
        except ValueError:
            return
        if not handlers:
            self._subs.pop(topic, None)

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        handlers = list(self._subs.get(topic, ()))
        if not handlers:
            return
        results = await asyncio.gather(
            *(self._run(handler, payload) for handler in handlers),
            return_exceptions=True,
        )
        current = asyncio.current_task()
        cancelling = getattr(current, "cancelling", None)
        publisher_cancelling = bool(cancelling and cancelling() > 0)
        for handler, result in zip(handlers, results):
            if isinstance(result, asyncio.CancelledError):
                if publisher_cancelling:
                    # The publish itself was cancelled; do not swallow that.
                    raise result
                # A subscriber raising CancelledError spontaneously must
                # not cancel its publisher: log and isolate it like any
                # other handler failure.
                logger.warning(
                    "event bus handler %s raised CancelledError on topic "
                    "%s without publisher cancellation; ignoring",
                    handler, topic)
                continue
            if isinstance(result, (asyncio.TimeoutError, TimeoutError)):
                logger.warning(
                    "event bus handler %s timed out after %.1fs on topic %s",
                    handler, self.handler_timeout, topic,
                )
            elif isinstance(result, BaseException):
                logger.exception(
                    "event bus handler %s failed on topic %s", handler, topic,
                    exc_info=result,
                )

    async def _run(self, handler: Handler, payload: dict[str, Any]) -> None:
        # Each handler gets its own shallow copy so one handler mutating the
        # payload cannot affect siblings or the publisher.
        deadline = asyncio.get_running_loop().time() + self.handler_timeout

        def remaining() -> float:
            return max(0.0, deadline - asyncio.get_running_loop().time())

        if _is_async_handler(handler):
            result = handler(dict(payload))
            # Defensive: an async-classified handler must return an
            # awaitable; if it returns None (or anything non-awaitable),
            # treat it as completed rather than raising
            # "TypeError: 'NoneType' object can't be awaited".
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, timeout=remaining())
            return
        # Sync handler: worker thread, bounded wait. On timeout wait_for
        # cancels our wait; the thread itself cannot be killed and runs
        # to completion in the background (documented above). A sync
        # handler returning None is complete; one returning an awaitable
        # (e.g. an unwrapped async function) has it awaited here.
        result = await asyncio.wait_for(
            asyncio.to_thread(handler, dict(payload)), timeout=remaining())
        if inspect.isawaitable(result):
            await asyncio.wait_for(result, timeout=remaining())
