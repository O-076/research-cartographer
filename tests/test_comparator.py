"""Stable edge ids and an end-to-end Comparator run on the synthetic corpus."""

import asyncio
import json
import re
import uuid

from src.agents.comparator import ComparatorAgent, _edge_id
from src.core.config import get_settings
from src.core.ledger import get_ledger
from tests.fakes import chat_response, fake
from tests.fixtures import corpus

_PAIR = re.compile(r"Claim A \(id=([^,]+),.*?Claim B \(id=([^,]+),", re.S)


def test_edge_id_is_stable_uuid5():
    first = _edge_id("A1", "supports", "B1")
    assert first == _edge_id("A1", "supports", "B1")
    assert uuid.UUID(first).version == 5
    assert first == str(
        uuid.uuid5(uuid.NAMESPACE_URL, "research-cartographer:edge:A1:supports:B1")
    )


def test_edge_id_depends_on_direction_and_type():
    ids = {
        _edge_id("A1", "supports", "B1"),
        _edge_id("B1", "supports", "A1"),
        _edge_id("A1", "contradicts", "B1"),
    }
    assert len(ids) == 3


def _fake_llm(body: dict) -> dict:
    """Answer each pair in the prompt from corpus.LLM_VERDICTS."""
    prompt = body["messages"][1]["content"]
    edges = []
    for source, target in _PAIR.findall(prompt):
        relationship, strength = corpus.LLM_VERDICTS[(source, target)]
        edges.append(
            {
                "source_claim_id": source,
                "target_claim_id": target,
                "relationship": relationship,
                "strength": strength,
                "reasoning": "fixture",
            }
        )
    return chat_response(json.dumps({"edges": edges}))


async def _collect(agent: ComparatorAgent) -> list:
    return [e async for e in agent.run(corpus.claims("paper-A"), corpus.others("paper-A"))]


def test_comparator_end_to_end_on_corpus(monkeypatch):
    monkeypatch.setenv("RC_COMPARATOR_PAIRS_PER_CALL", "2")
    get_settings.cache_clear()
    agent = fake(ComparatorAgent)(responses=[_fake_llm])

    edges = asyncio.run(_collect(agent))

    assert {(e.source_claim_id, e.type, e.target_claim_id) for e in edges} == (
        corpus.EXPECTED_EDGES
    )
    for edge in edges:
        assert edge.id == _edge_id(edge.source_claim_id, edge.type, edge.target_claim_id)

    # 5 candidate pairs at 2 per call: 3 chat calls, every pair sent exactly once.
    prompts = [r["body"]["messages"][1]["content"] for r in agent.requests]
    assert len(prompts) == 3
    sent = sorted(p for prompt in prompts for p in _PAIR.findall(prompt))
    assert sent == sorted((n, e) for n, e, _ in corpus.EXPECTED_PAIRS)

    rows = [
        json.loads(line)
        for line in get_ledger().usage_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [(r["agent"], r["purpose"], r["status"]) for r in rows] == [
        ("comparator", "compare_pairs", "ok")
    ] * 3
    assert {r["paper_id"] for r in rows} == {"paper-A"}


def test_comparator_rerun_yields_same_edge_ids():
    first = asyncio.run(_collect(fake(ComparatorAgent)(responses=[_fake_llm])))
    second = asyncio.run(_collect(fake(ComparatorAgent)(responses=[_fake_llm])))
    assert {e.id for e in first} == {e.id for e in second}


def test_comparator_skips_batch_on_unparseable_reply():
    agent = fake(ComparatorAgent)(responses=[chat_response("not json at all")])
    assert asyncio.run(_collect(agent)) == []


def test_comparator_nothing_to_compare_makes_no_calls():
    agent = fake(ComparatorAgent)()
    edges = asyncio.run(_collect_empty(agent))
    assert edges == [] and agent.requests == []


async def _collect_empty(agent: ComparatorAgent) -> list:
    return [e async for e in agent.run(corpus.claims("paper-A"), [])]
