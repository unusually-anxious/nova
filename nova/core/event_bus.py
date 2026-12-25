"""Publish/subscribe event bus with handler isolation.

Both sync and async handlers are supported: a sync handler (e.g. the
dashboard SSE queue push) runs inline and its return value is used as-is;
if it returns an awaitable, that awaitable is awaited. Async handlers are
bounded by a timeout so one slow subscriber cannot block a publisher
indefinitely. Handler failures are logged, never propagated to publishers
or to sibling handlers.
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
        for handler, result in zip(handlers, results):
            if isinstance(result, asyncio.CancelledError):
                # The publish itself was cancelled; do not swallow that.
                raise result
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
        result = handler(dict(payload))
        if inspect.isawaitable(result):
            await asyncio.wait_for(result, timeout=self.handler_timeout)
