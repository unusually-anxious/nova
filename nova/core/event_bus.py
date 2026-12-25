"""Asynchronous publish/subscribe event bus with handler isolation."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

Handler = Callable[[dict[str, Any]], Awaitable[None]]


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Handler) -> None:
        self._subs[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Handler) -> None:
        handlers = self._subs.get(topic, [])
        if handler in handlers:
            handlers.remove(handler)

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        handlers = list(self._subs.get(topic, ()))
        if not handlers:
            return
        results = await asyncio.gather(
            *(self._run(handler, topic, payload) for handler in handlers),
            return_exceptions=True,
        )
        for handler, result in zip(handlers, results):
            if isinstance(result, BaseException):
                logger.exception(
                    "event bus handler %s failed on topic %s", handler, topic,
                    exc_info=result,
                )

    @staticmethod
    async def _run(handler: Handler, topic: str, payload: dict[str, Any]) -> None:
        await handler(payload)
