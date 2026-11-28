"""Edge writes that match no claim, and embedding-free browser payloads.

GraphManager runs against a fake session; no Neo4j connection is made.
"""

import asyncio
from typing import Any

from src.agents.cartographer import CartographerAgent
from src.graph.graph_manager import GraphManager
from src.graph.schema import Claim, Concept, Edge, browser_props, claim_to_props, concept_to_props


class _FakeResult:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records

    async def single(self) -> dict[str, Any] | None:
        return self._records[0] if self._records else None

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for record in self._records:
            yield record


class _FakeSession:
    def __init__(self, results: list[list[dict[str, Any]]]) -> None:
        self._results = list(results)

    async def __aenter__(self) -> "_FakeSession":
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def run(self, query: str, params: dict[str, Any] | None = None) -> _FakeResult:
        return _FakeResult(self._results.pop(0))


def _manager(*results: list[dict[str, Any]]) -> GraphManager:
    manager = GraphManager.__new__(GraphManager)
    manager._database = None
    session = _FakeSession(list(results))
    manager._session = lambda: session
    return manager


def _edge() -> Edge:
    return Edge(
        id="e1",
        source_claim_id="A1",
        target_claim_id="invented",
        type="supports",
        strength=0.9,
        reasoning="fixture",
    )


def test_add_edge_returns_none_when_no_claim_matches():
    assert asyncio.run(_manager([]).add_edge(_edge())) is None


def test_add_edge_reports_created_and_existing():
    assert asyncio.run(_manager([{"created": True}]).add_edge(_edge())) is True
    assert asyncio.run(_manager([{"created": False}]).add_edge(_edge())) is False


class _FakeGraph:
    def __init__(self, add_result: bool | None) -> None:
        self.add_result = add_result
        self.updated: list[str] = []

    async def add_edge(self, edge: Edge) -> bool | None:
        return self.add_result

    async def update_edge(self, edge: Edge) -> None:
        self.updated.append(edge.id)


class _FakeEmitter:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    async def emit_edge_added(self, data: dict[str, Any]) -> None:
        self.events.append(("edge_added", data["id"]))

    async def emit_edge_updated(self, data: dict[str, Any]) -> None:
        self.events.append(("edge_updated", data["id"]))


def _write(add_result: bool | None) -> tuple[bool, _FakeGraph, _FakeEmitter]:
    graph, emitter = _FakeGraph(add_result), _FakeEmitter()
    carto = CartographerAgent(graph_manager=graph, delta_emitter=emitter)
    written = asyncio.run(carto._write_edge(_edge()))
    return written, graph, emitter


def test_cartographer_does_not_count_or_emit_unwritten_edge():
    written, graph, emitter = _write(None)
    assert written is False
    assert emitter.events == [] and graph.updated == []


def test_cartographer_counts_and_emits_written_edges():
    assert _write(True)[0] is True and _write(True)[2].events == [("edge_added", "e1")]
    written, graph, emitter = _write(False)
    assert written is True
    assert emitter.events == [("edge_updated", "e1")] and graph.updated == ["e1"]


def test_browser_props_drops_only_embedding():
    claim = Claim(
        id="A1",
        paper_id="paper-A",
        text="t",
        type="finding",
        confidence=0.9,
        section="results",
        embedding=[0.1] * 3072,
    )
    stored = claim_to_props(claim)
    payload = browser_props(stored)
    assert "embedding" not in payload
    assert payload == {k: v for k, v in stored.items() if k != "embedding"}
    assert len(stored["embedding"]) == 3072  # storage props are untouched

    concept = Concept(id="k1", name="sleep", embedding=[0.2] * 3072)
    assert browser_props(concept_to_props(concept)) == {"id": "k1", "name": "sleep"}


def test_full_graph_nodes_have_no_embeddings():
    nodes = [
        {"label": "Claim", "n": {"id": "A1", "text": "t", "embedding": [0.1] * 3072}},
        {"label": "Concept", "n": {"id": "k1", "name": "sleep", "embedding": [0.2] * 3072}},
        {"label": "Paper", "n": {"id": "paper-A", "title": "P"}},
    ]
    snapshot = asyncio.run(_manager(nodes, []).get_full_graph())
    assert snapshot["nodes"] == [
        {"label": "Claim", "id": "A1", "text": "t"},
        {"label": "Concept", "id": "k1", "name": "sleep"},
        {"label": "Paper", "id": "paper-A", "title": "P"},
    ]
