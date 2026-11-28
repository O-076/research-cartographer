"""OpenAlex novelty lookups: keyword search, novelty basis, key in params, no mailto,
keyless fallback, 429 retry, no key in logs."""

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
FALLBACK_RESULT = (0.8, "OpenAlex API unavailable. AI estimated novelty: Few studies.", "llm_fallback")
KEYWORDS = ["model X", "beat-Y", "robustness!"]


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch) -> list[float]:
    """Reset per-process counters and the warn-once flag; record sleeps instead of waiting."""
    sleeps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(gap_finder, "_openalex_sleep", no_sleep)
    monkeypatch.setattr(gap_finder, "_missing_key_warned", False)
    monkeypatch.setattr(gap_finder, "_novelty_sources", dict.fromkeys(gap_finder.NOVELTY_BASES, 0))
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

    novelty, evidence, basis = asyncio.run(
        agent._compute_novelty_score("Does X, really, beat Y?", KEYWORDS)
    )

    (request,) = calls
    assert request.url.host == "api.openalex.org"
    assert request.url.params["api_key"] == KEY
    assert request.url.params["search"] == "model X beat Y robustness"
    assert "really" not in str(request.url)
    assert "mailto" not in request.url.params
    assert "mailto" not in str(request.url)
    assert "mailto" not in request.headers["User-Agent"]
    assert evidence.startswith("OpenAlex found 5 related papers")
    assert (novelty, basis) == (0.75, "openalex")
    assert agent.requests == []  # no LLM fallback
    assert gap_finder.novelty_source_counts() == {
        "openalex": 1, "openalex_no_hits": 0, "llm_fallback": 0, "deterministic": 0
    }


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_key_makes_no_request_and_warns_once(monkeypatch, caplog, value):
    if value is not None:
        monkeypatch.setenv("OPENALEX_API_KEY", value)
    agent, calls = _agent(_ok(5), responses=[FALLBACK, FALLBACK])

    with caplog.at_level(logging.WARNING, logger="src.agents.gap_finder"):
        first = asyncio.run(agent._compute_novelty_score("Question one?", KEYWORDS))
        second = asyncio.run(agent._compute_novelty_score("Question two?", KEYWORDS))

    assert calls == []
    assert first == second == FALLBACK_RESULT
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

    result = asyncio.run(agent._compute_novelty_score("Rate limited?", KEYWORDS))

    assert len(calls) == 3
    assert fresh_state == [0.1, 1.0, 2.0]  # throttle, then two backoffs
    assert result == FALLBACK_RESULT
    assert gap_finder.novelty_source_counts() == {
        "openalex": 0, "openalex_no_hits": 0, "llm_fallback": 1, "deterministic": 0
    }


def test_key_appears_in_no_log_message(monkeypatch, caplog):
    """Full run at DEBUG on every logger: transport error, 429, success, counts line."""
    monkeypatch.setenv("OPENALEX_API_KEY", KEY)
    claims = [Claim(paper_id="p1", text="A"), Claim(paper_id="p2", text="B")]
    gaps = chat_response(json.dumps({"gaps": [
        {"question": "Gap one?", "related_claim_ids": [claims[0].id], "reasoning": "r",
         "keywords": ["kw one"]},
        {"question": "Gap two?", "related_claim_ids": [claims[1].id], "reasoning": "r",
         "keywords": ["kw two"]},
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
        r.getMessage()
        == "novelty_sources openalex=0 openalex_no_hits=1 llm_fallback=1 deterministic=0"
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
        asyncio.run(agent._compute_novelty_score("Control?", KEYWORDS))

    assert any(KEY in r.getMessage() for r in caplog.records if r.name == "httpx")


def test_zero_hits_keep_the_score_with_no_hits_basis(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", KEY)
    agent, calls = _agent(_ok(0))
    novelty, evidence, basis = asyncio.run(
        agent._compute_novelty_score("Is Q open?", ["sparse routing", "Q"])
    )
    assert (novelty, basis) == (0.95, "openalex_no_hits")
    assert "OpenAlex found 0 related papers for keywords 'sparse routing Q'" in evidence
    assert calls[0].url.params["search"] == "sparse routing Q"
    assert agent.requests == []
    counts = gap_finder.novelty_source_counts()
    assert (counts["openalex"], counts["openalex_no_hits"]) == (0, 1)


def test_no_keywords_makes_no_request_and_uses_the_fallback(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", KEY)
    agent, calls = _agent(_ok(5))
    assert asyncio.run(agent._compute_novelty_score("No keywords?", [])) == FALLBACK_RESULT
    assert calls == []


def test_failed_fallback_is_labelled_deterministic():
    agent, _ = _agent(_ok(5), responses=[chat_response("not json")])
    _, evidence, basis = asyncio.run(agent._compute_novelty_score("Anything?", KEYWORDS))
    assert basis == "deterministic" and evidence.startswith("Web search failed")


def test_run_sends_keywords_and_stores_the_basis(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", KEY)
    claims = [Claim(paper_id="p1", text="A"), Claim(paper_id="p2", text="B")]
    question = "Does sparse routing, in model Omicron, transfer to speech tasks?"
    gaps = chat_response(json.dumps({"gaps": [{
        "question": question, "related_claim_ids": [claims[0].id], "reasoning": "r",
        "keywords": [" sparse routing ", "speech recognition", "", 7, "Omicron", "transfer", "x"],
    }]}))
    agent, calls = _agent(_ok(12), responses=[gaps])

    async def collect():
        return [q async for q in agent.run(claims)]

    (q,) = asyncio.run(collect())
    (request,) = calls
    assert request.url.params["search"] == "sparse routing speech recognition Omicron transfer"
    assert "Does" not in request.url.params["search"]
    assert (q.novelty_score, q.novelty_basis) == (0.65, "openalex")
    from src.graph.schema import question_to_props
    assert question_to_props(q)["novelty_basis"] == "openalex"
    prompt = agent.requests[0]["body"]["messages"][0]["content"]
    assert "2 to 4 short search keywords" in prompt
