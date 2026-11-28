"""Usage ledger rows and run manifest, produced from fake responses."""

import asyncio
import hashlib
import json
from datetime import datetime, timezone

import httpx
import pytest

from src.agents import base_agent
from src.core.ledger import LEDGER_FIELDS, get_ledger, make_run_id
from tests.fakes import FakeAgent, chat_response


def _rows() -> list[dict]:
    lines = get_ledger().usage_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_chat_call_writes_one_ledger_line():
    agent = FakeAgent(
        responses=[chat_response(reasoning_tokens=12, cached_tokens=64)]
    )
    asyncio.run(
        agent.chat_completion(
            "hello", agent="extractor", purpose="extract_claims", paper_id="paper-1"
        )
    )
    (row,) = _rows()
    print(json.dumps(row))
    assert tuple(row) == LEDGER_FIELDS
    assert row["agent"] == "extractor"
    assert row["purpose"] == "extract_claims"
    assert row["model"] == "gpt-5.4-mini"
    assert row["model_returned"] == "gpt-5.4-mini-2026-03-17"
    assert row["paper_id"] == "paper-1"
    assert row["prompt_tokens"] == 120
    assert row["completion_tokens"] == 30
    assert row["reasoning_tokens"] == 12
    assert row["cached_tokens"] == 64
    assert row["attempt"] == 1
    assert row["status"] == "ok"
    assert row["finish_reason"] == "stop"
    assert LEDGER_FIELDS.index("finish_reason") == LEDGER_FIELDS.index("status") + 1
    assert isinstance(row["latency_ms"], int)


def test_embedding_call_records_embedding_deployment():
    agent = FakeAgent()
    asyncio.run(agent.get_embedding("x", agent="extractor", purpose="claim_embedding"))
    (row,) = _rows()
    assert row["model"] == "text-embedding-3-large"
    assert row["prompt_tokens"] == 5
    assert row["completion_tokens"] is None
    assert row["finish_reason"] is None


def test_each_retry_attempt_gets_its_own_row(monkeypatch):
    monkeypatch.setattr(base_agent, "BACKOFF_MIN_SECONDS", 0)
    monkeypatch.setattr(base_agent, "BACKOFF_MAX_SECONDS", 0)
    request = httpx.Request("POST", "https://example.invalid")
    throttled = httpx.HTTPStatusError(
        "throttled", request=request, response=httpx.Response(429, request=request)
    )
    agent = FakeAgent(responses=[throttled, chat_response()])
    asyncio.run(agent.chat_completion("hi", agent="comparator", purpose="compare_pairs"))
    rows = _rows()
    assert [(r["attempt"], r["status"]) for r in rows] == [(1, "http_429"), (2, "ok")]
    assert rows[0]["prompt_tokens"] is None


def test_exhausted_retries_reraise_and_log_every_attempt(monkeypatch):
    monkeypatch.setattr(base_agent, "BACKOFF_MIN_SECONDS", 0)
    monkeypatch.setattr(base_agent, "BACKOFF_MAX_SECONDS", 0)
    failure = httpx.ConnectError("down")
    agent = FakeAgent(responses=[failure, failure, failure])
    with pytest.raises(httpx.ConnectError):
        asyncio.run(agent.chat_completion("hi", agent="gap_finder", purpose="find_gaps"))
    assert [r["status"] for r in _rows()] == ["request_error"] * 3


def test_manifest_has_settings_prompt_hashes_and_embedding_deployment():
    agent = FakeAgent()
    asyncio.run(
        agent.chat_completion(
            "hi", system_prompt="Inline prompt.", agent="gap_finder", purpose="novelty"
        )
    )
    manifest = json.loads(get_ledger().manifest_path.read_text(encoding="utf-8"))
    expected = hashlib.sha256(FakeAgent.SYSTEM_PROMPT.encode()).hexdigest()
    assert manifest["system_prompts_sha256"]["FakeAgent"] == expected
    assert "gap_finder.novelty" in manifest["system_prompts_sha256"]
    assert manifest["embedding_deployment"] == "text-embedding-3-large"
    assert manifest["settings"]["chat_api_version"] == "2024-12-01-preview"
    assert "azure_openai_endpoint" not in manifest["settings"]
    assert "git_commit" in manifest


def test_run_id_uses_start_time_and_label():
    started = datetime(2026, 11, 28, 9, 30, 5, tzinfo=timezone.utc)
    assert make_run_id(started, None) == "20261128T093005Z"
    assert make_run_id(started, "nano trial/1") == "20261128T093005Z-nano-trial-1"


def test_cost_uses_cached_rate_and_counts_reasoning_inside_output():
    # 120 prompt (64 cached), 30 completion of which 12 reasoning, gpt-5.4-mini.
    agent = FakeAgent(responses=[chat_response(reasoning_tokens=12, cached_tokens=64)])
    asyncio.run(agent.chat_completion("hi", agent="extractor", purpose="extract_claims"))
    (row,) = _rows()
    expected = (56 * 0.75 + 64 * 0.075 + 30 * 4.50) / 1_000_000
    assert row["cost_usd"] == pytest.approx(expected)
    assert get_ledger().total_usd == pytest.approx(expected)


def test_embedding_cost_and_running_total():
    agent = FakeAgent()
    for text in ("a", "b"):
        asyncio.run(agent.get_embedding(text, agent="extractor", purpose="claim_embedding"))
    rows = _rows()
    assert [r["cost_usd"] for r in rows] == [pytest.approx(5 * 0.13 / 1_000_000)] * 2
    assert get_ledger().total_usd == pytest.approx(10 * 0.13 / 1_000_000)


def test_unknown_deployment_has_null_cost_and_warns_once(caplog):
    agent = FakeAgent(
        responses=[chat_response(), chat_response()],
        azure_openai_deployment="unpriced-deployment",
    )
    with caplog.at_level("WARNING", logger="src.core.ledger"):
        for _ in range(2):
            asyncio.run(agent.chat_completion("hi", agent="extractor", purpose="p"))
    assert [r["cost_usd"] for r in _rows()] == [None, None]
    assert get_ledger().total_usd == 0.0
    warnings = [r for r in caplog.records if "No price for deployment" in r.getMessage()]
    assert len(warnings) == 1
