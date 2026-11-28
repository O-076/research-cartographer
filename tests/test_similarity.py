"""Cosine similarity and comparator candidate selection."""

import math

import pytest

from src.agents.base_agent import BaseAgent
from src.agents.comparator import ComparatorAgent
from src.graph.schema import Claim
from tests.fakes import fake
from tests.fixtures import corpus

cos = BaseAgent.cosine_similarity


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([1, 0], [1, 0], 1.0),
        ([1, 0], [0, 1], 0.0),
        ([1, 0], [-1, 0], -1.0),
        ([3, 4], [6, 8], 1.0),
        ([1, 1], [1, 0], 1 / math.sqrt(2)),
        ([], [], 0.0),
        ([1, 2], [1, 2, 3], 0.0),
        ([0, 0], [1, 0], 0.0),
    ],
)
def test_cosine_similarity(a, b, expected):
    assert cos(a, b) == pytest.approx(expected)


def _comparator() -> ComparatorAgent:
    return fake(ComparatorAgent)()


def test_prefilter_on_corpus_matches_expected_pairs():
    pairs = _comparator()._prefilter(corpus.claims("paper-A"), corpus.others("paper-A"))
    got = [(n.id, e.id, round(s, 4)) for n, e, s in pairs]
    assert got == [(n, e, pytest.approx(s, abs=1e-4)) for n, e, s in corpus.EXPECTED_PAIRS]


def test_prefilter_threshold_is_strict_and_configurable(monkeypatch):
    new = [Claim(id="n", paper_id="p1", embedding=[1.0, 0.0])]
    # cosine exactly 0.6 against [0.6, 0.8]
    existing = [Claim(id="e", paper_id="p2", embedding=[0.6, 0.8])]
    monkeypatch.setenv("RC_COMPARATOR_SIMILARITY_THRESHOLD", "0.6")
    from src.core.config import get_settings

    get_settings.cache_clear()
    assert _comparator()._prefilter(new, existing) == []
    monkeypatch.setenv("RC_COMPARATOR_SIMILARITY_THRESHOLD", "0.59")
    get_settings.cache_clear()
    assert len(_comparator()._prefilter(new, existing)) == 1


def test_prefilter_skips_claims_without_embeddings():
    new = [Claim(id="n", embedding=[]), Claim(id="m", embedding=[1.0])]
    existing = [Claim(id="e", embedding=[]), Claim(id="f", embedding=[1.0])]
    pairs = _comparator()._prefilter(new, existing)
    assert [(n.id, e.id) for n, e, _ in pairs] == [("m", "f")]
