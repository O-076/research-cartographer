"""Chat request payloads per model family."""

import asyncio
import logging

import pytest

from src.agents import base_agent
from src.agents.base_agent import is_reasoning_family
from tests.fakes import FakeAgent, chat_response


def _body(agent: FakeAgent, **kwargs) -> dict:
    asyncio.run(agent.chat_completion("hello", agent="test", purpose="payload", **kwargs))
    return agent.requests[-1]["body"]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("gpt-5.4-mini", True),
        ("gpt-5.4-nano", True),
        ("o3-mini", True),
        ("o1", True),
        ("gpt-4o", False),
        ("text-embedding-3-large", False),
        ("openai-prod", False),
    ],
)
def test_family_detection(name, expected):
    assert is_reasoning_family(name) is expected


def test_gpt5_uses_max_completion_tokens_and_no_temperature():
    body = _body(FakeAgent(), temperature=0.3, max_tokens=512)
    assert body["max_completion_tokens"] == 512
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert "reasoning_effort" not in body
    assert body["response_format"] == {"type": "json_object"}


def test_other_models_keep_max_tokens_and_temperature():
    agent = FakeAgent(azure_openai_deployment="gpt-4o")
    body = _body(agent, temperature=0.3, max_tokens=512, json_mode=False)
    assert body["max_tokens"] == 512
    assert body["temperature"] == 0.3
    assert "max_completion_tokens" not in body
    assert "response_format" not in body


def test_reasoning_effort_sent_only_when_set(monkeypatch):
    monkeypatch.setenv("RC_REASONING_EFFORT", "low")
    base_agent.get_settings.cache_clear()
    assert _body(FakeAgent())["reasoning_effort"] == "low"


def test_role_deployment_and_api_versions(monkeypatch):
    monkeypatch.setenv("RC_MODEL_EXTRACTOR", "gpt-5.4-nano")
    base_agent.get_settings.cache_clear()
    agent = FakeAgent()
    asyncio.run(agent.chat_completion("hi", agent="test", purpose="url"))
    asyncio.run(agent.get_embedding("hi", agent="test", purpose="url"))
    chat_url, embed_url = agent.requests[0]["url"], agent.requests[1]["url"]
    assert chat_url == (
        "https://example.invalid/openai/deployments/gpt-5.4-nano/chat/completions"
        "?api-version=2024-12-01-preview"
    )
    assert embed_url.endswith(
        "/deployments/text-embedding-3-large/embeddings?api-version=2024-06-01"
    )
    assert agent.requests[1]["body"] == {"input": "hi"}


def test_reasoning_warning_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(base_agent, "_reasoning_warning_logged", False)
    agent = FakeAgent(
        responses=[chat_response(reasoning_tokens=64), chat_response(reasoning_tokens=64)]
    )
    with caplog.at_level(logging.WARNING, logger="src.agents.base_agent"):
        asyncio.run(agent.chat_completion("a", agent="test", purpose="warn"))
        asyncio.run(agent.chat_completion("b", agent="test", purpose="warn"))
    warnings = [r for r in caplog.records if "reasoning tokens" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "name, expected",
    [
        ("gpt-5.4-mini", True),
        ("gpt-4o", True),
        ("o3-mini", True),
        ("o1", True),
        ("o1-mini", False),
        ("o1-preview", False),
    ],
)
def test_json_mode_support(name, expected):
    assert base_agent.supports_json_mode(name) is expected
    body = _body(FakeAgent(azure_openai_deployment=name))
    assert ("response_format" in body) is expected
