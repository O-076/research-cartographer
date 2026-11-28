"""Claim verifier candidate selection and result bucketing."""

import asyncio
import json
import re

from src.agents.claim_verifier import ClaimVerifierAgent
from src.core.config import get_settings
from tests.fakes import chat_response, fake

_ID = re.compile(r'<claim id="([^"]+)"')


def _claim(claim_id: str, vector: list[float]) -> dict:
    return {"id": claim_id, "text": f"text {claim_id}", "paper_title": "P", "embedding": vector}


def _verifier(reply=None) -> ClaimVerifierAgent:
    return fake(ClaimVerifierAgent)(
        responses=[reply or chat_response('{"results": []}')],
        embed=lambda text: [1.0, 0.0],
    )


def _sent_ids(agent: ClaimVerifierAgent) -> list[str]:
    chat = [r for r in agent.requests if "messages" in r["body"]]
    return _ID.findall(chat[0]["body"]["messages"][1]["content"]) if chat else []


def test_selection_threshold_inclusive_sorted_and_skips_missing_embeddings():
    claims = [
        _claim("low", [0.39, 0.921]),     # cosine ~0.39, below 0.40
        _claim("edge", [0.4, 0.9165]),    # cosine ~0.40001, kept (>=)
        _claim("best", [1.0, 0.0]),
        _claim("mid", [0.8, 0.6]),
        _claim("none", []),
    ]
    agent = _verifier()
    result = asyncio.run(agent.verify("statement", claims))
    assert _sent_ids(agent) == ["best", "mid", "edge"]
    assert result["total_claims_checked"] == 3


def test_selection_caps_at_top_k(monkeypatch):
    monkeypatch.setenv("RC_VERIFIER_TOP_K", "2")
    get_settings.cache_clear()
    claims = [_claim(f"c{i}", [1.0, i / 10]) for i in range(5)]
    agent = _verifier()
    result = asyncio.run(agent.verify("statement", claims))
    assert _sent_ids(agent) == ["c0", "c1"]
    assert result["total_claims_checked"] == 2


def test_no_candidates_makes_no_chat_call():
    agent = _verifier()
    result = asyncio.run(agent.verify("statement", [_claim("x", [0.0, 1.0])]))
    assert result == {"supports": [], "contradicts": [], "neutral": [], "total_claims_checked": 0}
    assert _sent_ids(agent) == []


def test_results_bucketed_and_unknown_ids_ignored():
    reply = chat_response(
        json.dumps(
            {
                "results": [
                    {"id": "a", "relation": "Supports", "reason": "r1"},
                    {"id": "b", "relation": "contradicts", "reason": "r2"},
                    {"id": "c", "relation": "unsure", "reason": "r3"},
                    {"id": "ghost", "relation": "supports", "reason": "r4"},
                ]
            }
        )
    )
    claims = [_claim("a", [1.0, 0.0]), _claim("b", [1.0, 0.1]), _claim("c", [1.0, 0.2])]
    result = asyncio.run(_verifier(reply).verify("statement", claims))
    assert [e["claim_id"] for e in result["supports"]] == ["a"]
    assert [e["claim_id"] for e in result["contradicts"]] == ["b"]
    assert [e["claim_id"] for e in result["neutral"]] == ["c"]
    assert result["supports"][0]["similarity_score"] == 1.0
    assert result["total_claims_checked"] == 3


def test_embedding_failure_returns_empty():
    agent = fake(ClaimVerifierAgent)(embed_responses=[ValueError("bad")])
    result = asyncio.run(agent.verify("statement", [_claim("a", [1.0, 0.0])]))
    assert result["total_claims_checked"] == 0
