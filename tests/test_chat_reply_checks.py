"""chat_completion rejects truncated and empty replies instead of returning them."""

import asyncio
import json
import logging

import pytest

from src.agents.base_agent import LLMResponseError
from src.core.ledger import get_ledger
from tests.fakes import FakeAgent, chat_response


def _call(agent: FakeAgent) -> str:
    return asyncio.run(
        agent.chat_completion(
            "hi", agent="extractor", purpose="extract_claims", paper_id="paper-1"
        )
    )


def _warnings(caplog) -> list:
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and r.getMessage().startswith("LLM response")
    ]


def test_length_finish_reason_raises_and_warns(caplog):
    agent = FakeAgent(responses=[chat_response('{"claims": [', finish_reason="length")])
    with caplog.at_level(logging.WARNING, logger="src.agents.base_agent"):
        with pytest.raises(LLMResponseError, match="truncated"):
            _call(agent)

    (warning,) = _warnings(caplog)
    assert (warning.agent, warning.purpose) == ("extractor", "extract_claims")
    assert warning.finish_reason == "length"

    (line,) = get_ledger().usage_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["finish_reason"] == "length"


@pytest.mark.parametrize("content", [None, "", "   "])
def test_none_or_empty_content_raises_and_warns(caplog, content):
    agent = FakeAgent(responses=[chat_response(content)])
    with caplog.at_level(logging.WARNING, logger="src.agents.base_agent"):
        with pytest.raises(LLMResponseError, match="empty"):
            _call(agent)

    (warning,) = _warnings(caplog)
    assert (warning.agent, warning.purpose) == ("extractor", "extract_claims")


def test_normal_reply_is_returned():
    assert _call(FakeAgent(responses=[chat_response('{"ok": true}')])) == '{"ok": true}'
