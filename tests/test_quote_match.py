"""Quote verification against chunk text: normalization, exact and near matches."""

import asyncio
import json
import logging

import pytest

from src.agents.extractor import ExtractorAgent
from src.core.config import get_settings
from src.ingestion.quote_match import excerpt, find_quote, match_quote, normalize
from tests.fakes import chat_response, fake

CHUNK = (
    "We trained the invented Model Gamma on the synthetic corpus Delta. "
    "Gradient clipping at norm one stabilised training across all runs, and "
    "the final accuracy rose from 71.0 to 74.5 points on the held-out split. "
    "Further details are given in the appendix."
)


def test_normalize_folds_case_ligatures_whitespace_and_hyphens():
    assert normalize("  The ﬁnal   Eﬃcient\n result ") == "the final efficient result"
    assert normalize("consoli-\ndation") == "consolidation"
    assert normalize("consoli- dation") == "consolidation"
    assert normalize("state-of-the-art") == "state-of-the-art"
    assert normalize("soft­hyphen") == "softhyphen"
    assert normalize("café") == normalize("café")


def test_exact_quote_is_verified_with_offset_in_normalized_chunk():
    quote = "Gradient clipping at norm one stabilised training"
    found = match_quote(quote, CHUNK)
    assert found is not None and found.exact
    assert found.offset == normalize(CHUNK).index(normalize(quote))
    assert CHUNK[found.orig_start : found.orig_end] == quote


def test_quote_matches_across_hyphenated_line_break():
    chunk = "The method improves memory consoli- dation in all trials."
    found = match_quote("improves memory consolidation in all trials", chunk)
    assert found is not None and found.exact
    chunk_newline = "The method improves memory consoli-\ndation in all trials."
    assert match_quote("improves memory consolidation", chunk_newline).exact


def test_quote_matches_chunk_with_ligature():
    chunk = "The ﬁnal accuracy rose by three points."
    found = match_quote("The final accuracy rose by three points", chunk)
    assert found is not None and found.exact
    assert chunk[found.orig_start : found.orig_end].startswith("The ﬁnal")


def test_near_match_is_accepted():
    # 20 tokens, one changed word: 19/20 = 95% in order.
    quote = (
        "Gradient clipping at norm one stabilised training across all runs and the "
        "final accuracy grew from 71.0 to 74.5 points"
    )
    found = match_quote(quote, CHUNK)
    assert found is not None and not found.exact
    assert found.share >= 0.9
    assert CHUNK[found.orig_start :].startswith("Gradient clipping")


def test_near_match_below_ninety_percent_is_rejected():
    quote = "Gradient clipping at norm two destabilised training across some runs"
    assert match_quote(quote, CHUNK) is None


def test_unrelated_sentence_is_rejected():
    assert match_quote("Participants were recruited through an online panel.", CHUNK) is None
    assert match_quote("", CHUNK) is None


def test_scattered_tokens_outside_the_window_are_rejected():
    # Every token of the quote is in the chunk, but spread far beyond 1.5x.
    assert match_quote("trained clipping accuracy appendix", CHUNK) is None


def test_find_quote_prefers_first_exact_chunk_and_excerpt_has_context():
    chunks = ["Unrelated opening text.", CHUNK, CHUNK]
    position, found = find_quote("final accuracy rose from 71.0 to 74.5", chunks)
    assert position == 1 and found.exact
    long_chunk = "x" * 600 + " the key sentence is here. " + "y" * 600
    _, found = find_quote("the key sentence is here", [long_chunk])
    text = excerpt(long_chunk, found)
    assert "the key sentence is here" in text
    assert len(text) <= len("the key sentence is here") + 2 * 250


# ---------------------------------------------------------------------------
# Extractor integration
# ---------------------------------------------------------------------------


def _claim(quote: str) -> dict:
    return {
        "text": "Gradient clipping stabilises Model Gamma training.",
        "type": "finding",
        "confidence": 0.9,
        "section": "results",
        "concepts": [],
        "quote": quote,
    }


def _extract(claims: list[dict]) -> tuple[list, ExtractorAgent]:
    agent = fake(ExtractorAgent)(responses=[chat_response(json.dumps({"claims": claims}))])
    chunks = [{"content": "Unrelated text about a survey."}, {"content": CHUNK}]

    async def collect():
        return [c async for c, _ in agent.run("paper-1", chunks=chunks)]

    return asyncio.run(collect()), agent


def test_extractor_stores_verified_quote_and_excerpt(caplog):
    with caplog.at_level(logging.INFO, logger="src.agents.extractor"):
        (claim,), agent = _extract([_claim("Gradient clipping at norm one stabilised training")])
    assert claim.quote_verified is True
    assert claim.quote_char_offset == normalize(CHUNK).index("gradient clipping")
    assert "Gradient clipping at norm one stabilised training" in claim.source_chunk_text
    assert claim.source_chunk_text == CHUNK  # short chunk: the context covers it all
    (done,) = [r for r in caplog.records if r.getMessage() == "Extractor finished"]
    assert (done.claims, done.quotes_verified, done.verified_share) == (1, 1, 1.0)
    prompt = agent.requests[0]["body"]["messages"][0]["content"]
    assert '"quote"' in prompt and "at most 40 words" in prompt


def test_extractor_keeps_unverified_claim_flagged():
    (claim,), _ = _extract([_claim("A sentence that is not in any chunk at all.")])
    assert claim.quote_verified is False
    assert claim.quote_char_offset is None
    assert claim.quote == "A sentence that is not in any chunk at all."


def test_extractor_can_drop_unverified_claims(monkeypatch):
    monkeypatch.setenv("RC_DROP_UNVERIFIED_CLAIMS", "true")
    get_settings.cache_clear()
    claims, agent = _extract(
        [_claim("Not in the text."), _claim("the final accuracy rose from 71.0 to 74.5")]
    )
    assert [c.quote_verified for c in claims] == [True]
    # The dropped claim was never embedded.
    embedded = [r for r in agent.requests if "input" in r["body"]]
    assert len(embedded) == 1


@pytest.mark.parametrize("missing", [True, False])
def test_missing_quote_field_is_unverified(missing):
    item = _claim("")
    if missing:
        item.pop("quote")
    (claim,), _ = _extract([item])
    assert claim.quote_verified is False and claim.quote == ""
