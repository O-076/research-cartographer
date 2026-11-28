"""Extractor: retry, split and skip when a reply ends with finish_reason "length" (fake client)."""

import asyncio
import json
import logging

from src.agents.extractor import FIRST_ATTEMPT_MAX_TOKENS, ExtractorAgent, split_chunks
from src.core.config import get_settings
from tests.fakes import chat_response, fake

# Invented text: two sentences in one chunk.
FIRST = "Model Sigma doubles throughput on benchmark Omega."
SECOND = "Model Sigma halves memory use on benchmark Omega."
CHUNKS = [{"content": f"{FIRST} {SECOND}", "metadata": {"section": "results"}}]


def _claim(quote: str) -> dict:
    return {"text": quote, "type": "finding", "confidence": 0.9,
            "section": "results", "concepts": [], "quote": quote}


def _reply(*quotes: str) -> dict:
    return chat_response(json.dumps({"claims": [_claim(q) for q in quotes]}))


TRUNCATED = chat_response('{"claims": [', finish_reason="length")


def _chat_bodies(agent) -> list[dict]:
    return [r["body"] for r in agent.requests if "messages" in r["body"]]


def _run(agent, chunks=CHUNKS):
    async def collect():
        return [c async for c, _ in agent.run("paper-1", chunks=chunks)]

    return asyncio.run(collect())


def _llm(truncate):
    """Fake model: truncate when ``truncate(body)`` is true, else quote each sentence sent."""

    def answer(body):
        if truncate(body):
            return TRUNCATED
        user = body["messages"][1]["content"]
        return _reply(*[s for s in (FIRST, SECOND) if s in user])

    return answer


def _limit(body) -> int:
    return body.get("max_completion_tokens") or body.get("max_tokens")


def test_first_attempt_keeps_its_limit_and_needs_no_retry():
    agent = fake(ExtractorAgent)(responses=[_reply(FIRST)])
    claims = _run(agent)
    assert [c.text for c in claims] == [FIRST]
    assert [_limit(b) for b in _chat_bodies(agent)] == [FIRST_ATTEMPT_MAX_TOKENS] == [4096]
    assert agent.last_stats == {"truncated": 0, "retries": 0, "splits": 0, "halves_skipped": 0}


def test_truncated_reply_is_retried_once_with_the_retry_limit():
    agent = fake(ExtractorAgent)(responses=[_llm(lambda b: _limit(b) == 4096)])
    claims = _run(agent)
    bodies = _chat_bodies(agent)
    assert [_limit(b) for b in bodies] == [4096, get_settings().extractor_retry_max_tokens]
    assert get_settings().extractor_retry_max_tokens == 12000
    # Same messages on the retry; only the limit differs.
    assert bodies[0]["messages"] == bodies[1]["messages"]
    assert [c.text for c in claims] == [FIRST, SECOND]
    assert all(c.quote_verified for c in claims)
    assert agent.last_stats == {"truncated": 1, "retries": 1, "splits": 0, "halves_skipped": 0}


def test_retry_limit_comes_from_settings(monkeypatch):
    monkeypatch.setenv("RC_EXTRACTOR_RETRY_MAX_TOKENS", "9000")
    get_settings.cache_clear()
    agent = fake(ExtractorAgent)(responses=[_llm(lambda b: _limit(b) == 4096)])
    _run(agent)
    assert [_limit(b) for b in _chat_bodies(agent)] == [4096, 9000]


def test_second_truncation_splits_at_a_sentence_boundary():
    whole = lambda b: FIRST in b["messages"][1]["content"] and SECOND in b["messages"][1]["content"]  # noqa: E731
    agent = fake(ExtractorAgent)(responses=[_llm(whole)])
    claims = _run(agent)

    bodies = _chat_bodies(agent)
    assert len(bodies) == 4
    halves = [b["messages"][1]["content"] for b in bodies[2:]]
    assert FIRST in halves[0] and SECOND not in halves[0]
    assert SECOND in halves[1] and FIRST not in halves[1]
    assert [_limit(b) for b in bodies[2:]] == [12000, 12000]
    assert [c.text for c in claims] == [FIRST, SECOND]
    assert all(c.quote_verified for c in claims)
    assert agent.last_stats == {"truncated": 2, "retries": 1, "splits": 1, "halves_skipped": 0}


def test_half_that_still_truncates_is_skipped_with_a_warning(caplog):
    agent = fake(ExtractorAgent)(responses=[_llm(lambda b: SECOND in b["messages"][1]["content"])])
    with caplog.at_level(logging.WARNING, logger="src.agents.extractor"):
        claims = _run(agent)

    assert [c.text for c in claims] == [FIRST]
    assert len(_chat_bodies(agent)) == 4
    skipped = [r for r in caplog.records
               if r.getMessage() == "Extraction half still truncated; skipped"]
    assert len(skipped) == 1 and skipped[0].half == 2 and skipped[0].paper_id == "paper-1"
    assert agent.last_stats == {"truncated": 3, "retries": 1, "splits": 1, "halves_skipped": 1}


def test_stats_reset_per_run():
    agent = fake(ExtractorAgent)(responses=[_llm(lambda b: _limit(b) == 4096)])
    _run(agent)
    agent.responses = [_reply(FIRST)]
    _run(agent)
    assert agent.last_stats["retries"] == 0


def test_split_chunks_prefers_a_chunk_boundary_near_the_middle():
    chunks = [{"content": f"Part {i}. Sentence {i}.", "metadata": {"i": i}} for i in range(4)]
    first, second = split_chunks(chunks)
    assert first == chunks[:2] and second == chunks[2:]


def test_split_chunks_cuts_one_chunk_into_verbatim_parts():
    text = "Alpha one. Beta two is longer. Gamma three. Delta four."
    first, second = split_chunks([{"content": text, "metadata": {"section": "methods"}}])
    assert first[0]["content"] + second[0]["content"] == text
    assert first[0]["content"] == "Alpha one. Beta two is longer. "
    assert first[0]["metadata"] == second[0]["metadata"] == {"section": "methods"}


def test_split_chunks_falls_back_to_whitespace_then_middle():
    first, second = split_chunks([{"content": "aaa bbb ccc dddd"}])
    assert (first[0]["content"], second[0]["content"]) == ("aaa bbb ", "ccc dddd")
    first, second = split_chunks([{"text": "abcdef"}])
    assert (first[0]["text"], second[0]["text"]) == ("abc", "def")
    assert split_chunks([{"content": "a"}]) == [[{"content": "a"}]]
