"""Extractor dedup behavior: chunk dedup by id, and no claim dedup.

Claim dedup is not implemented (docs/DECISIONS.md section 1). The second
test pins the current behavior so a future dedup change is a visible diff.
"""

import asyncio
import json

from src.agents.extractor import ExtractorAgent
from tests.fakes import chat_response, fake


def _extractor(**kwargs) -> ExtractorAgent:
    return fake(ExtractorAgent)(**kwargs)


def test_fetch_chunks_dedups_by_id_across_section_queries():
    agent = _extractor()
    calls: list[tuple[str | None, int]] = []

    async def query(query, paper_id=None, section=None, top_k=10):
        calls.append((section, top_k))
        # Every section query returns the same two chunks plus one unique one.
        return [
            {"id": "c1", "content": "shared one"},
            {"id": "c2", "content": "shared two"},
            {"id": f"only-{section}", "content": section},
        ]

    agent.query_foundry_iq = query
    chunks = asyncio.run(agent._fetch_chunks("paper-1"))
    ids = [c["id"] for c in chunks]
    assert ids[:2] == ["c1", "c2"]
    assert len(ids) == len(set(ids)) == 2 + 5
    assert all(section is not None for section, _ in calls)  # no broad fallback


def test_fetch_chunks_dedups_by_content_prefix_without_id_and_falls_back():
    agent = _extractor()
    sections: list[str | None] = []

    async def query(query, paper_id=None, section=None, top_k=10):
        sections.append(section)
        return [{"content": "same text"}]

    agent.query_foundry_iq = query
    chunks = asyncio.run(agent._fetch_chunks("paper-1"))
    assert chunks == [{"content": "same text"}]
    assert sections[-1] is None  # fewer than 3 chunks triggers the broad query


def test_identical_claims_are_not_deduplicated():
    claim = {
        "text": "X improves Y.",
        "type": "finding",
        "confidence": 0.9,
        "section": "results",
        "concepts": [],
    }
    reply = chat_response(json.dumps({"claims": [claim, claim]}))
    agent = _extractor(responses=[reply])

    async def collect():
        chunks = [{"content": "X improves Y.", "metadata": {"section": "results"}}]
        return [c async for c, _ in agent.run("paper-1", chunks=chunks)]

    claims = asyncio.run(collect())
    assert [c.text for c in claims] == ["X improves Y.", "X improves Y."]
    assert claims[0].id != claims[1].id
    assert claims[0].embedding == [0.1, 0.2, 0.3]
    assert claims[0].source_chunk_text == "X improves Y."


def test_unknown_section_becomes_other_with_one_info_count(caplog):
    import logging

    base = {"type": "finding", "confidence": 0.9, "concepts": [], "quote": ""}
    claims = [
        {**base, "text": "Model Nu wins on set P.", "section": "Conclusion"},
        {**base, "text": "Model Nu uses 4 heads.", "section": " Results "},
        {**base, "text": "Model Nu is small.", "section": None},
        {**base, "text": "Model Nu is fast."},
        {**base, "text": "Model Nu is cheap.", "section": 7},
    ]
    agent = _extractor(responses=[chat_response(json.dumps({"claims": claims}))])

    async def collect():
        chunks = [{"content": "Model Nu wins on set P.", "metadata": {"section": "results"}}]
        return [c async for c, _ in agent.run("paper-1", chunks=chunks)]

    with caplog.at_level(logging.INFO, logger="src.agents.extractor"):
        got = asyncio.run(collect())
    assert [c.section for c in got] == ["other", "results", "unknown", "unknown", "other"]
    (log,) = [r for r in caplog.records if r.getMessage() == "Section labels coerced to other"]
    assert (log.paper_id, log.count) == ("paper-1", 2)
