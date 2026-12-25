from __future__ import annotations

import pytest

from nova.core.event_bus import EventBus


@pytest.mark.asyncio
async def test_pubsub_delivers_to_all_subscribers():
    bus = EventBus()
    seen_a, seen_b = [], []
    bus.subscribe("t", lambda p: seen_a.append(p))
    bus.subscribe("t", lambda p: seen_b.append(p))
    await bus.publish("t", {"x": 1})
    assert seen_a == [{"x": 1}]
    assert seen_b == [{"x": 1}]


@pytest.mark.asyncio
async def test_handler_exception_does_not_break_others():
    bus = EventBus()
    seen = []

    async def broken(payload):
        raise RuntimeError("boom")

    bus.subscribe("t", broken)
    bus.subscribe("t", lambda p: seen.append(p))
    await bus.publish("t", {"ok": True})
    assert seen == [{"ok": True}]


@pytest.mark.asyncio
async def test_unsubscribe():
    bus = EventBus()
    seen = []
    handler = lambda p: seen.append(p)  # noqa: E731
    bus.subscribe("t", handler)
    bus.unsubscribe("t", handler)
    await bus.publish("t", {"x": 1})
    assert seen == []


@pytest.mark.asyncio
async def test_unknown_topic_is_noop():
    bus = EventBus()
    await bus.publish("never", {"x": 1})
