"""Comparator candidate selection: per-claim top-k, dedup, order, cap, filter."""

import logging

import pytest

from src.agents.comparator import ComparatorAgent
from src.core.config import get_settings
from tests.fakes import fake
from tests.fixtures import corpus


def _select(monkeypatch=None, env: dict | None = None, **kwargs):
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    new = kwargs.pop("new", corpus.claims("paper-A"))
    existing = kwargs.pop("existing", corpus.others("paper-A"))
    return fake(ComparatorAgent)()._select_candidates(new, existing, **kwargs)


def _ids(batches) -> list[list[tuple[str, str]]]:
    return [[(a.id, b.id) for a, b, _ in batch] for batch in batches]


def test_default_selection_batches_by_paper_pair_in_similarity_order():
    assert _ids(_select()) == [
        [("A1", "B1"), ("A2", "B2"), ("A1", "B2")],
        [("A3", "C1"), ("A3", "C3")],
    ]


def test_top_k_limits_pairs_per_new_claim(monkeypatch):
    batches = _select(monkeypatch, {"RC_COMPARATOR_TOP_K": "1"})
    pairs = sorted(p for batch in _ids(batches) for p in batch)
    assert pairs == [("A1", "B1"), ("A2", "B2"), ("A3", "C1")]


def test_unordered_duplicates_and_self_pairs_are_dropped():
    every = corpus.claims()
    pairs = [p for batch in _ids(_select(new=every, existing=every)) for p in batch]
    keys = [frozenset(p) for p in pairs]
    assert len(keys) == len(set(keys))
    assert all(a != b for a, b in pairs)


def test_ties_are_ordered_by_claim_ids(monkeypatch):
    batches = _select(monkeypatch, {"RC_COMPARATOR_PAIRS_PER_CALL": "1"})
    first_of_each = [batch[0] for batch in _ids(batches)]
    # A1-B1 and A3-C1 both have similarity 1.0; A1 sorts first.
    assert first_of_each[0] == ("A1", "B1")


def test_call_cap_keeps_most_similar_prefix_and_logs_cut(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="src.agents.comparator"):
        batches = _select(
            monkeypatch,
            {"RC_COMPARATOR_MAX_CALLS": "1", "RC_COMPARATOR_PAIRS_PER_CALL": "2"},
        )
    # A1-B1 opens the only call; A3-C1 would need a second one, so it and
    # every less similar pair are cut.
    assert _ids(batches) == [[("A1", "B1")]]
    (cut,) = [r for r in caplog.records if "cap reached" in r.getMessage()]
    assert cut.pairs_cut == 4


def test_claim_filter_applies_to_both_sides():
    batches = _select(claim_filter=lambda c: c.id not in ("A1", "C1"))
    pairs = [p for batch in _ids(batches) for p in batch]
    assert pairs and all("A1" not in p and "C1" not in p for p in pairs)


def test_candidate_counts_are_logged(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="src.agents.comparator"):
        _select(monkeypatch, {"RC_COMPARATOR_TOP_K": "1"})
    (record,) = [r for r in caplog.records if r.getMessage() == "Comparator candidates"]
    assert record.paper_id == "paper-A"
    assert record.new_claims == 4
    assert record.pairs_above_threshold == 5
    assert record.pairs_after_top_k == 3
    assert record.calls_planned == 2


@pytest.mark.parametrize("value", ["0"])
def test_top_k_zero_selects_nothing(monkeypatch, value):
    assert _select(monkeypatch, {"RC_COMPARATOR_TOP_K": value}) == []
