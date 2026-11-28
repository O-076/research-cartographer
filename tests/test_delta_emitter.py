"""DeltaEmitter message shapes and dead-subscriber cleanup."""

import asyncio
import json
from datetime import datetime

import pytest

from src.graph.delta_emitter import DeltaEmitter


class RecordingSocket:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[dict] = []
        self.fail = fail

    async def send_text(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("closed")
        self.sent.append(json.loads(text))


@pytest.mark.parametrize(
    "method, args, expected_type, expected_data",
    [
        ("emit_paper_status", ("p1", "complete"), "paper_status",
         {"paper_id": "p1", "status": "complete"}),
        ("emit_node_added", ({"id": "n1", "label": "Claim"},), "node_added",
         {"id": "n1", "label": "Claim"}),
        ("emit_edge_added", ({"id": "e1", "source": "a", "target": "b"},), "edge_added",
         {"id": "e1", "source": "a", "target": "b"}),
        ("emit_edge_updated", ({"id": "e1", "strength": 0.5},), "edge_updated",
         {"id": "e1", "strength": 0.5}),
        ("emit_question_added", ({"id": "q1", "question": "Why?"},), "question_added",
         {"id": "q1", "question": "Why?"}),
        ("emit_question_resolved", ("q1",), "question_resolved", {"question_id": "q1"}),
    ],
)
def test_message_shapes(method, args, expected_type, expected_data):
    emitter = DeltaEmitter()
    ws = RecordingSocket()

    async def run():
        await emitter.subscribe(ws)
        await getattr(emitter, method)(*args)

    asyncio.run(run())
    (message,) = ws.sent
    assert set(message) == {"type", "data", "timestamp"}
    assert message["type"] == expected_type
    assert message["data"] == expected_data
    assert datetime.fromisoformat(message["timestamp"]).tzinfo is not None
    assert emitter.event_count == 1


def test_dead_subscribers_are_dropped_and_others_still_receive():
    emitter = DeltaEmitter()
    alive, dead = RecordingSocket(), RecordingSocket(fail=True)

    async def run():
        await emitter.subscribe(dead)
        await emitter.subscribe(alive)
        await emitter.emit_node_added({"id": "n1"})
        await emitter.emit_node_added({"id": "n2"})

    asyncio.run(run())
    assert [m["data"]["id"] for m in alive.sent] == ["n1", "n2"]
    assert emitter.subscriber_count == 1
    assert emitter.event_count == 2


def test_emit_without_subscribers_counts_event():
    emitter = DeltaEmitter()
    asyncio.run(emitter.emit("custom", {"k": 1}))
    assert emitter.event_count == 1 and emitter.subscriber_count == 0
