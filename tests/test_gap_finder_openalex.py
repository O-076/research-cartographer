"""OpenAlex novelty lookups: key in params, no mailto, keyless fallback, 429 retry, no key in logs."""

import asyncio
import json
import logging

import httpx
import pytest

import src.api.main  # noqa: F401  applies the app logging config (httpx, httpcore at WARNING)
from src.agents import gap_finder
from src.agents.gap_finder import GapFinderAgent
from src.graph.schema import Claim
from tests.fakes import chat_response, fake

KEY = "oa-test-key-7f3c9e21"
FALLBACK = chat_response(json.dumps({"score": 0.8, "evidence": "Few studies."}))


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch) -> list[float]:
    """Reset per-process counters and the warn-once flag; record sleeps instead of waiting."""
    sleeps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(gap_finder, "_openalex_sleep", no_sleep)
    monkeypatch.setattr(gap_finder, "_missing_key_warned", False)
    monkeypatch.setattr(
        gap_finder, "_novelty_sources", {"openalex": 0, "llm_fallback": 0, "deterministic": 0}
    )
    return sleeps


def _agent(handler, responses=None) -> tuple[GapFinderAgent, list[httpx.Request]]:
    """Return a fake-LLM GapFinder whose OpenAlex calls go to ``handler``."""
    calls: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    agent = fake(GapFinderAgent)(responses=responses or [FALLBACK])
    agent._openalex_transport = httpx.MockTransport(record)
    return agent, calls


def _ok(count: int):
    return lambda request: httpx.Response(200, json={"meta": {"count": count}})


def test_key_sent_as_query_param_and_mailto_absent(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", KEY)
    agent, calls = _agent(_ok(5))

    novelty, evidence = asyncio.run(agent._compute_novelty_score("Does X, really, beat Y?"))

    (request,) = calls
    assert request.url.host == "api.openalex.org"
    assert request.url.params["api_key"] == KEY
    assert request.url.params["search"] == "Does X really beat Y"
    assert "mailto" not in request.url.params
    assert "mailto" not in str(request.url)
    assert "mailto" not in request.headers["User-Agent"]
    assert evidence.startswith("OpenAlex found 5 related papers")
    assert novelty == 0.75
    assert agent.requests == []  # no LLM fallback
    assert gap_finder.novelty_source_counts() == {
        "openalex": 1, "llm_fallback": 0, "deterministic": 0
    }


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_key_makes_no_request_and_warns_once(monkeypatch, caplog, value):
    if value is not None:
        monkeypatch.setenv("OPENALEX_API_KEY", value)
    agent, calls = _agent(_ok(5), responses=[FALLBACK, FALLBACK])

    with caplog.at_level(logging.WARNING, logger="src.agents.gap_finder"):
        first = asyncio.run(agent._compute_novelty_score("Question one?"))
        second = asyncio.run(agent._compute_novelty_score("Question two?"))

    assert calls == []
    assert first == second == (0.8, "OpenAlex API unavailable. AI estimated novelty: Few studies.")
    assert [r["body"]["messages"][1]["content"] for r in agent.requests] == [
        "Question one?", "Question two?"
    ]
    warnings = [r for r in caplog.records if "OPENALEX_API_KEY" in r.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert gap_finder.novelty_source_counts()["llm_fallback"] == 2


def test_429_retries_then_falls_back(monkeypatch, fresh_state):
    monkeypatch.setenv("OPENALEX_API_KEY", KEY)
    agent, calls = _agent(lambda request: httpx.Response(429))

    novelty, evidence = asyncio.run(agent._compute_novelty_score("Rate limited?"))

    assert len(calls) == 3
    assert fresh_state == [0.1, 1.0, 2.0]  # throttle, then two backoffs
    assert (novelty, evidence) == (0.8, "OpenAlex API unavailable. AI estimated novelty: Few studies.")
    assert gap_finder.novelty_source_counts() == {
        "openalex": 0, "llm_fallback": 1, "deterministic": 0
    }


def test_key_appears_in_no_log_message(monkeypatch, caplog):
    """Full run at DEBUG on every logger: transport error, 429, success, counts line."""
    monkeypatch.setenv("OPENALEX_API_KEY", KEY)
    claims = [Claim(paper_id="p1", text="A"), Claim(paper_id="p2", text="B")]
    gaps = chat_response(json.dumps({"gaps": [
        {"question": "Gap one?", "related_claim_ids": [claims[0].id], "reasoning": "r"},
        {"question": "Gap two?", "related_claim_ids": [claims[1].id], "reasoning": "r"},
    ]}))
    replies = iter([
        httpx.ConnectError(f"cannot reach {KEY}"),  # error text carrying the key
        httpx.Response(429),
        httpx.Response(200, json={"meta": {"count": 0}}),
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    agent, calls = _agent(handler, responses=[gaps, FALLBACK])

    async def collect():
        return [q async for q in agent.run(claims)]

    caplog.set_level(logging.DEBUG)
    questions = asyncio.run(collect())

    assert len(calls) == 3 and len(questions) == 2
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING
    assert any(
        r.getMessage() == "novelty_sources openalex=1 llm_fallback=1 deterministic=0"
        for r in caplog.records
    )
    assert any(r.name == "src.agents.gap_finder" and r.levelno == logging.DEBUG
               for r in caplog.records)
    for record in caplog.records:
        assert KEY not in record.getMessage()
        assert KEY not in repr(vars(record))
    assert KEY not in caplog.text


def test_httpx_would_log_key_at_info(monkeypatch, caplog):
    """Control: the WARNING level on the httpx logger is what keeps the key out."""
    monkeypatch.setenv("OPENALEX_API_KEY", KEY)
    agent, _ = _agent(_ok(1))

    with caplog.at_level(logging.INFO, logger="httpx"):
        asyncio.run(agent._compute_novelty_score("Control?"))

    assert any(KEY in r.getMessage() for r in caplog.records if r.name == "httpx")
