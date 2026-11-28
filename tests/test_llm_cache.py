"""RC_LLM_CACHE: keyed responses on disk, zero-cost cache_hit ledger rows."""

import asyncio
import json

import pytest

from src.core.config import get_settings
from src.core.ledger import get_ledger
from src.core.llm_cache import cache_key
from tests.fakes import FakeAgent, chat_response


@pytest.fixture
def cache_on(monkeypatch):
    monkeypatch.setenv("RC_LLM_CACHE", "true")
    get_settings.cache_clear()


def _rows() -> list[dict]:
    lines = get_ledger().usage_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _chat(agent, prompt="hello"):
    return asyncio.run(agent.chat_completion(prompt, agent="extractor", purpose="p"))


def test_cache_off_by_default():
    assert get_settings().llm_cache is False
    agent = FakeAgent(responses=[chat_response("x"), chat_response("x")])
    _chat(agent)
    _chat(agent)
    assert len(agent.requests) == 2


def test_cache_hit_sends_nothing_and_writes_zero_cost_row(cache_on):
    agent = FakeAgent(responses=[chat_response('{"a": 1}', cached_tokens=64)])
    first = _chat(agent)
    second = FakeAgent(responses=[RuntimeError("must not be called")])
    assert _chat(second) == first
    assert second.requests == []

    fresh, hit = _rows()
    assert fresh["status"] == "ok" and fresh["cost_usd"] > 0
    assert hit["status"] == "cache_hit"
    assert hit["cost_usd"] == 0
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "model_returned"):
        assert hit[key] == fresh[key]
    assert get_ledger().total_usd == pytest.approx(fresh["cost_usd"])


@pytest.mark.parametrize(
    "reply",
    [chat_response("{}", finish_reason="length"), chat_response(""), chat_response(None)],
)
def test_truncated_or_empty_replies_are_not_stored(cache_on, reply):
    agent = FakeAgent(responses=[reply, chat_response("ok")])
    with pytest.raises(Exception):
        _chat(agent)
    _chat(agent)
    assert len(agent.requests) == 2


def test_different_prompt_misses(cache_on):
    agent = FakeAgent(responses=[chat_response("a"), chat_response("b")])
    assert _chat(agent, "one") == "a"
    assert _chat(agent, "two") == "b"
    assert len(agent.requests) == 2


def test_embeddings_are_cached_per_text_across_batches(cache_on):
    agent = FakeAgent()

    def batch(texts):
        return asyncio.run(
            agent.get_embeddings_batch(texts, agent="extractor", purpose="claim_embedding")
        )

    batch(["alpha", "beta"])
    batch(["beta", "gamma"])
    assert [r["body"]["input"] for r in agent.requests] == [["alpha", "beta"], ["gamma"]]
    statuses = [r["status"] for r in _rows()]
    assert statuses.count("cache_hit") == 1
    # A batched vector is stored under the single-text key get_embedding uses.
    asyncio.run(agent.get_embedding("gamma", agent="extractor", purpose="claim_embedding"))
    assert len(agent.requests) == 2
    assert [r["status"] for r in _rows()].count("cache_hit") == 2


def test_key_depends_on_deployment_api_version_and_body():
    body = {"messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 10}
    base = cache_key("d1", "v1", body)
    assert base == cache_key("d1", "v1", dict(reversed(list(body.items()))))
    assert base != cache_key("d2", "v1", body)
    assert base != cache_key("d1", "v2", body)
    assert base != cache_key("d1", "v1", {**body, "max_completion_tokens": 11})
