"""Per-role reasoning effort, effort-dependent token limits and cache-stable request bodies."""

import asyncio
import hashlib
import json

import pytest

from src.agents.comparator import (
    _CONTRADICTION_CHECK_PROMPT,
    _SYSTEM_PROMPT,
    ComparatorAgent,
)
from src.agents.extractor import ExtractorAgent
from src.core.config import ROLES, Settings, get_settings
from src.core.ledger import get_ledger
from src.core.llm_cache import cache_key
from tests.fakes import FakeAgent, chat_response, fake
from tests.fixtures import corpus

TITLES = {"paper-A": "Paper A title", "paper-B": "Paper B title", "paper-C": "Paper C title"}
# Invented text, one chunk.
CHUNK_TEXT = "Model Sigma doubles throughput on benchmark Omega."
CHUNKS = [{"content": CHUNK_TEXT, "metadata": {"section": "results"}}]

# Digests captured from master (commit 439257d) before per-role effort existed:
# Comparator bodies with RC_REASONING_EFFORT=low and RC_COMPARATOR_TOKENS_BASE=4000,
# extraction bodies with no effort and no token overrides.
COMPARATOR_LOW_4000_DIGESTS = (
    "092f4c915d69d712dba7e94bcb30b21f17417654baf99ad198b9ed9f00956b6d",
    "1134253a5a90ca6ef95155d0647c6cf27c53ec22dc1da807d838600f3f2bf531",
)
EXTRACTOR_DEFAULT_DIGESTS = (
    "ba860ccc237a86d3cf232f1f799c3826ba93a0a4f954343cd79ea8a03578b02d",
    "165a9a96a99c3b408abb804f0192decfd9c66b19ffd3c4b290be5e1d94c5ca3b",
)


def _digests(bodies: list[dict], deployment: str = "gpt-5.4-mini") -> tuple[str, str]:
    """Return (sha256 of the sorted serialized bodies, sha256 of their sorted cache keys)."""
    raw = sorted(json.dumps(b) for b in bodies)
    keys = sorted(cache_key(deployment, "2024-12-01-preview", b) for b in bodies)
    return (
        hashlib.sha256("\n".join(raw).encode("utf-8")).hexdigest(),
        hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest(),
    )


def comparator_bodies(responses=None) -> list[dict]:
    agent = fake(ComparatorAgent)(
        responses=responses or [lambda body: chat_response(json.dumps({"r": []}))]
    )

    async def collect():
        return [
            e
            async for e in agent.run(
                corpus.claims("paper-A"), corpus.others("paper-A"), titles=TITLES
            )
        ]

    asyncio.run(collect())
    return [r["body"] for r in agent.requests if "messages" in r["body"]]


def extractor_bodies() -> list[dict]:
    reply = {"claims": [{"text": CHUNK_TEXT, "type": "finding", "confidence": 0.9,
                         "section": "results", "concepts": [], "quote": CHUNK_TEXT}]}
    agent = fake(ExtractorAgent)(responses=[chat_response(json.dumps(reply))])

    async def collect():
        return [c async for c, _ in agent.run("paper-1", chunks=CHUNKS)]

    asyncio.run(collect())
    return [r["body"] for r in agent.requests if "messages" in r["body"]]


def _set_env(monkeypatch, **values: str) -> None:
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Cache-stable bodies
# ---------------------------------------------------------------------------


def test_comparator_bodies_match_previous_low_effort_4000_bodies():
    bodies = comparator_bodies()
    assert bodies and all(b["reasoning_effort"] == "low" for b in bodies)
    assert _digests(bodies) == COMPARATOR_LOW_4000_DIGESTS


def test_extraction_bodies_match_previous_default_bodies():
    bodies = extractor_bodies()
    assert bodies and all("reasoning_effort" not in b for b in bodies)
    assert _digests(bodies) == EXTRACTOR_DEFAULT_DIGESTS


# ---------------------------------------------------------------------------
# Role overrides
# ---------------------------------------------------------------------------


def test_defaults_set_only_the_comparator_and_classifier():
    s = Settings()
    assert s.reasoning_effort_comparator == "low"
    assert s.reasoning_effort_classifier == "low"
    for role in ROLES:
        if role not in ("comparator", "classifier"):
            assert getattr(s, f"reasoning_effort_{role}") is None
            assert s.effort_for(role) is None
    assert s.effort_for("comparator") == "low"
    assert s.effort_for("classifier") == "low"


def test_role_value_overrides_global(monkeypatch):
    _set_env(monkeypatch, RC_REASONING_EFFORT="medium", RC_REASONING_EFFORT_GAP="high")
    s = get_settings()
    assert s.effort_for("gap") == "high"
    assert s.effort_for("extractor") == "medium"
    assert s.effort_for("comparator") == "low"
    assert s.effort_for("") == "medium"


def test_empty_role_value_uses_global(monkeypatch):
    _set_env(monkeypatch, RC_REASONING_EFFORT="medium", RC_REASONING_EFFORT_COMPARATOR="")
    assert get_settings().effort_for("comparator") == "medium"


def test_empty_role_value_without_global_is_unset(monkeypatch):
    _set_env(monkeypatch, RC_REASONING_EFFORT_COMPARATOR="")
    s = get_settings()
    assert s.effort_for("comparator") is None
    assert s.comparator_tokens_base_effective() == 50
    assert s.contradiction_check_max_tokens_effective() == 400
    assert all("reasoning_effort" not in b for b in comparator_bodies())


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        Settings().effort_for("planner")


def test_extractor_body_uses_its_role_effort(monkeypatch):
    _set_env(monkeypatch, RC_REASONING_EFFORT_EXTRACTOR="minimal")
    assert all(b["reasoning_effort"] == "minimal" for b in extractor_bodies())


def test_fake_agent_body_follows_extractor_role(monkeypatch):
    _set_env(monkeypatch, RC_REASONING_EFFORT="low", RC_REASONING_EFFORT_EXTRACTOR="high")
    agent = FakeAgent()
    asyncio.run(agent.chat_completion("hi", agent="test", purpose="role"))
    assert agent.requests[-1]["body"]["reasoning_effort"] == "high"


# ---------------------------------------------------------------------------
# Token limits
# ---------------------------------------------------------------------------


def _check_reply(body: dict) -> dict:
    """Mark every pair a contradiction, then confirm it in the check."""
    if body["messages"][0]["content"] == _SYSTEM_PROMPT:
        user = body["messages"][1]["content"]
        count = user.count("\nA claim: <claim>")
        rows = [[n, "CONTRADICTS", "ab", 0.9, "r"] for n in range(1, count + 1)]
        return chat_response(json.dumps({"r": rows}))
    return chat_response(json.dumps({"same_scope": True, "conflict": True, "reason": "ok"}))


def _limits(bodies: list[dict], system: str) -> set[int]:
    return {b["max_completion_tokens"] for b in bodies if b["messages"][0]["content"] == system}


def _efforts(bodies: list[dict], system: str) -> set:
    return {b.get("reasoning_effort") for b in bodies if b["messages"][0]["content"] == system}


def test_default_effort_raises_comparator_and_check_limits(monkeypatch):
    _set_env(monkeypatch, RC_COMPARATOR_PAIRS_PER_CALL="1")
    bodies = comparator_bodies([_check_reply])
    assert _limits(bodies, _SYSTEM_PROMPT) == {40 + 4000}
    assert _limits(bodies, _CONTRADICTION_CHECK_PROMPT) == {3000}
    assert _efforts(bodies, _CONTRADICTION_CHECK_PROMPT) == {"low"}


def test_effort_none_keeps_previous_limits(monkeypatch):
    _set_env(monkeypatch, RC_COMPARATOR_PAIRS_PER_CALL="1", RC_REASONING_EFFORT_COMPARATOR="none")
    bodies = comparator_bodies([_check_reply])
    assert _limits(bodies, _SYSTEM_PROMPT) == {40 + 50}
    assert _limits(bodies, _CONTRADICTION_CHECK_PROMPT) == {400}
    assert _efforts(bodies, _SYSTEM_PROMPT) == {"none"}


def test_explicit_limits_win_over_effort_defaults(monkeypatch):
    _set_env(
        monkeypatch,
        RC_COMPARATOR_PAIRS_PER_CALL="1",
        RC_COMPARATOR_TOKENS_BASE="700",
        RC_CONTRADICTION_CHECK_MAX_TOKENS="900",
    )
    bodies = comparator_bodies([_check_reply])
    assert _limits(bodies, _SYSTEM_PROMPT) == {40 + 700}
    assert _limits(bodies, _CONTRADICTION_CHECK_PROMPT) == {900}


def test_global_effort_alone_does_not_change_comparator_limits_when_role_is_none(monkeypatch):
    _set_env(monkeypatch, RC_REASONING_EFFORT="high", RC_REASONING_EFFORT_COMPARATOR="none")
    s = get_settings()
    assert s.comparator_tokens_base_effective() == 50
    assert s.contradiction_check_max_tokens_effective() == 400


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_records_effective_effort_per_role(monkeypatch):
    _set_env(monkeypatch, RC_REASONING_EFFORT="medium", RC_REASONING_EFFORT_REPORT="high")
    m = get_settings().manifest()
    assert m["resolved_reasoning_effort"] == {
        "extractor": "medium",
        "comparator": "low",
        "verifier": "medium",
        "gap": "medium",
        "report": "high",
        "classifier": "low",
    }
    assert m["resolved_comparator_tokens"] == {
        "comparator_tokens_base": 4000,
        "contradiction_check_max_tokens": 3000,
    }


def test_written_manifest_has_resolved_effort():
    asyncio.run(FakeAgent().chat_completion("hi", agent="test", purpose="manifest"))
    manifest = json.loads(get_ledger().manifest_path.read_text(encoding="utf-8"))
    efforts = manifest["settings"]["resolved_reasoning_effort"]
    assert efforts["comparator"] == "low"
    assert efforts["extractor"] is None


# ---------------------------------------------------------------------------
# Contradiction check prompt
# ---------------------------------------------------------------------------


def test_check_prompt_has_model_name_rule_after_conflict_sentence():
    conflict = (
        "They conflict only if they make incompatible statements about the same "
        "subject under a comparable setting."
    )
    rule = (
        "Different model names alone do not make the setting different when both "
        "claims are about the same component or training choice, such as an "
        "objective, a layer or a data setting, evaluated on comparable tasks."
    )
    assert f"{conflict} {rule} Output one JSON object:" in _CONTRADICTION_CHECK_PROMPT
