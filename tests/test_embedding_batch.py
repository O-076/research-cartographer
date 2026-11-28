"""Batched embedding requests: order, batch size, cache per text, reply checks (fake client)."""

import asyncio
import json

import pytest

from src.agents.base_agent import LLMResponseError
from src.agents.extractor import ExtractorAgent
from src.core.config import get_settings
from src.core.ledger import get_ledger
from tests.fakes import FakeAgent, chat_response, fake

VECTORS = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [0.6, 0.8], "d": [0.8, 0.6]}


def _batch(agent, texts, purpose="claim_embedding"):
    return asyncio.run(agent.get_embeddings_batch(texts, agent="extractor", purpose=purpose))


def _rows() -> list[dict]:
    path = get_ledger().usage_path
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_default_batch_size_is_64():
    assert get_settings().embed_batch_size == 64


def test_order_is_kept_with_duplicates_and_split_at_the_batch_size(monkeypatch):
    monkeypatch.setenv("RC_EMBED_BATCH_SIZE", "2")
    get_settings.cache_clear()
    agent = FakeAgent(embed=VECTORS.__getitem__)
    result = _batch(agent, ["c", "a", "b", "a", "d"])
    assert result == [VECTORS[t] for t in ["c", "a", "b", "a", "d"]]
    assert [r["body"]["input"] for r in agent.requests] == [["c", "a"], ["b", "d"]]
    assert len(_rows()) == 2  # one ledger row per request


def test_vectors_are_matched_by_index_not_position():
    def reversed_reply(body):
        items = [{"embedding": VECTORS[t], "index": i} for i, t in enumerate(body["input"])]
        return {"model": "m", "data": items[::-1], "usage": {"prompt_tokens": 4}}

    agent = FakeAgent(embed_responses=[reversed_reply])
    assert _batch(agent, ["a", "b", "c"]) == [VECTORS["a"], VECTORS["b"], VECTORS["c"]]


def test_wrong_vector_count_raises():
    agent = FakeAgent(embed_responses=[{"data": [{"embedding": [1.0], "index": 0}]}])
    with pytest.raises(LLMResponseError):
        _batch(agent, ["a", "b"])


def test_cached_texts_are_skipped_and_new_ones_cached_per_text(monkeypatch):
    monkeypatch.setenv("RC_LLM_CACHE", "true")
    get_settings.cache_clear()
    first = FakeAgent(embed=VECTORS.__getitem__)
    asyncio.run(first.get_embedding("a", agent="extractor", purpose="claim_embedding"))
    assert _batch(first, ["a", "b", "c"]) == [VECTORS["a"], VECTORS["b"], VECTORS["c"]]
    assert [r["body"]["input"] for r in first.requests] == ["a", ["b", "c"]]

    second = FakeAgent(embed_responses=[RuntimeError("must not be called")])
    assert _batch(second, ["c", "b", "a"]) == [VECTORS["c"], VECTORS["b"], VECTORS["a"]]
    assert second.requests == []
    hits = [r for r in _rows() if r["status"] == "cache_hit"]
    assert len(hits) == 4 and all(r["cost_usd"] == 0 for r in hits)


def test_extractor_sends_one_claim_and_one_concept_request_per_group():
    claims = [
        {"text": f"Model Pi claim {i}.", "type": "finding", "confidence": 0.9,
         "section": "results", "concepts": ["Routing", "Sparsity"] if i else ["Routing"],
         "quote": ""}
        for i in range(3)
    ]
    agent = fake(ExtractorAgent)(responses=[chat_response(json.dumps({"claims": claims}))])

    async def collect():
        chunks = [{"content": "Model Pi text.", "metadata": {"section": "results"}}]
        return [item async for item in agent.run("paper-1", chunks=chunks)]

    got = asyncio.run(collect())
    embeds = [r["body"]["input"] for r in agent.requests if "input" in r["body"]]
    assert embeds == [[c["text"] for c in claims], ["Routing", "Sparsity"]]
    assert [len(concepts) for _, concepts in got] == [1, 2, 2]
    assert all(claim.embedding == [0.1, 0.2, 0.3] for claim, _ in got)
    purposes = [r["purpose"] for r in _rows() if r["purpose"] != "extract_claims"]
    assert purposes == ["claim_embedding", "concept_embedding"]
