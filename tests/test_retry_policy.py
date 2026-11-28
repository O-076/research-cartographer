"""Retry only on transport errors, 429 and 5xx; honor Retry-After; one ledger row per attempt."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

from src.agents import base_agent
from src.agents.base_agent import is_retryable, retry_after_seconds
from src.core.ledger import get_ledger
from tests.fakes import FakeAgent, chat_response, http_error


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    recorded: list[float] = []

    async def no_sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(base_agent, "_retry_sleep", no_sleep)
    return recorded


def _rows() -> list[dict]:
    path = get_ledger().usage_path
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _chat(agent: FakeAgent) -> str:
    return asyncio.run(agent.chat_completion("hi", agent="test", purpose="retry"))


@pytest.mark.parametrize(
    "exc, expected",
    [
        (httpx.ConnectError("down"), True),
        (httpx.ReadTimeout("slow"), True),
        (http_error(429), True),
        (http_error(500), True),
        (http_error(503), True),
        (http_error(400), False),
        (http_error(401), False),
        (http_error(404), False),
        (http_error(408), False),
        (http_error(422), False),
        (ValueError("x"), False),
    ],
)
def test_is_retryable(exc, expected):
    assert is_retryable(exc) is expected


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_other_4xx_not_retried_single_ledger_row(status, sleeps):
    agent = FakeAgent(responses=[http_error(status), chat_response()])
    with pytest.raises(httpx.HTTPStatusError):
        _chat(agent)
    assert len(agent.requests) == 1
    assert [(r["attempt"], r["status"]) for r in _rows()] == [(1, f"http_{status}")]
    assert sleeps == []


def test_5xx_then_success_one_row_per_attempt(sleeps):
    agent = FakeAgent(responses=[http_error(500), http_error(503), chat_response("{}")])
    assert _chat(agent) == "{}"
    assert [(r["attempt"], r["status"]) for r in _rows()] == [
        (1, "http_500"),
        (2, "http_503"),
        (3, "ok"),
    ]
    assert sleeps == [1, 2]  # exponential backoff, no Retry-After


def test_retry_after_seconds_honored(sleeps):
    agent = FakeAgent(responses=[http_error(429, {"Retry-After": "7"}), chat_response()])
    _chat(agent)
    assert sleeps == [7.0]
    assert [r["status"] for r in _rows()] == ["http_429", "ok"]


def test_retry_after_http_date_honored(sleeps):
    when = datetime.now(timezone.utc) + timedelta(seconds=30)
    error = http_error(503, {"Retry-After": format_datetime(when, usegmt=True)})
    _chat(FakeAgent(responses=[error, chat_response()]))
    (delay,) = sleeps
    assert 25 <= delay <= 30


def test_retry_after_capped_and_invalid_ignored():
    assert retry_after_seconds(http_error(429, {"Retry-After": "86400"})) == (
        base_agent.RETRY_AFTER_MAX_SECONDS
    )
    assert retry_after_seconds(http_error(429, {"Retry-After": "soon"})) is None
    assert retry_after_seconds(http_error(429, {"Retry-After": "-5"})) == 0.0
    assert retry_after_seconds(http_error(429)) is None
    assert retry_after_seconds(httpx.ConnectError("x")) is None


def test_exhausted_429_reraises_after_max_attempts(sleeps):
    agent = FakeAgent(responses=[http_error(429, {"Retry-After": "1"})] * 3)
    with pytest.raises(httpx.HTTPStatusError):
        _chat(agent)
    assert [r["attempt"] for r in _rows()] == [1, 2, 3]
    assert sleeps == [1.0, 1.0]


def test_embeddings_follow_same_policy(sleeps):
    agent = FakeAgent(embed_responses=[httpx.ConnectError("down")])
    asyncio.run(agent.get_embedding("x", agent="test", purpose="retry"))
    assert [r["status"] for r in _rows()] == ["request_error", "ok"]

    agent = FakeAgent(embed_responses=[http_error(400)])
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(agent.get_embedding("x", agent="test", purpose="retry"))


def test_foundry_query_uses_policy(monkeypatch, sleeps):
    statuses = iter([503, 200])
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        seen.append(status)
        return httpx.Response(status, json={"results": [{"id": "c1"}]}, request=request)

    async def run():
        agent = FakeAgent()
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        agent._http_client = client
        try:
            return await agent.query_foundry_iq("q", paper_id="p1")
        finally:
            await client.aclose()

    assert asyncio.run(run()) == [{"id": "c1"}]
    assert seen == [503, 200] and sleeps == [1]

    def bad_request(request: httpx.Request) -> httpx.Response:
        seen.append(400)
        return httpx.Response(400, request=request)

    async def run_400():
        agent = FakeAgent()
        agent._http_client = httpx.AsyncClient(transport=httpx.MockTransport(bad_request))
        try:
            await agent.query_foundry_iq("q")
        finally:
            await agent.close()

    seen.clear()
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(run_400())
    assert seen == [400]
