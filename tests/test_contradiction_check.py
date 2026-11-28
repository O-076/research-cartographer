"""Single-pair contradiction check before a CONTRADICTS edge is written."""

import asyncio
import json
import logging

import pytest

from src.agents.comparator import (
    _CONTRADICTION_CHECK_PROMPT,
    ComparatorAgent,
    parse_check_details,
)
from src.core.ledger import get_ledger
from src.graph.schema import Claim, edge_to_props
from tests.fakes import chat_response, fake

A = Claim(id="a1", paper_id="pa", text="Auxiliary loss L helps model M on task T.", embedding=[1.0])
B = Claim(id="b1", paper_id="pb", text="Dropping loss L from model M on task T matches it.", embedding=[1.0])
TITLES = {"pa": "Invented paper one", "pb": "Invented paper two"}


def _agent(relation: str, check) -> ComparatorAgent:
    """Comparator whose compare call returns one row and whose check call returns ``check``."""

    def reply(body: dict) -> dict:
        if body["messages"][0]["content"] == _CONTRADICTION_CHECK_PROMPT:
            return check if isinstance(check, dict) else chat_response(check)
        return chat_response(json.dumps({"r": [[1, relation, "ab", 0.9, "loss L on task T"]]}))

    return fake(ComparatorAgent)(responses=[reply])


def _run(agent: ComparatorAgent) -> list:
    async def collect():
        return [e async for e in agent.compare_pairs([(A, B)], TITLES)]

    return asyncio.run(collect())


def _check(same_scope, conflict, reason="same model and task") -> str:
    return json.dumps(
        {"scope_a": "M on T", "scope_b": "M on T", "same_scope": same_scope,
         "conflict": conflict, "reason": reason}
    )


def test_confirmed_contradiction_is_kept_with_check_reason(caplog):
    agent = _agent("CONTRADICTS", _check(True, True))
    with caplog.at_level(logging.INFO, logger="src.agents.comparator"):
        (edge,) = _run(agent)
    assert edge.type == "contradicts"
    assert edge.check_reason == "same model and task"
    assert edge_to_props(edge)["check_reason"] == "same model and task"

    check = agent.requests[1]["body"]
    assert check["messages"][0]["content"] == _CONTRADICTION_CHECK_PROMPT
    assert "Invented paper one" in check["messages"][1]["content"]
    assert "a1" not in check["messages"][1]["content"]
    assert check["response_format"] == {"type": "json_object"}
    purposes = [
        json.loads(line)["purpose"]
        for line in get_ledger().usage_path.read_text(encoding="utf-8").splitlines()
    ]
    assert purposes == ["compare_pairs", "verify_contradiction"]
    (log,) = [r for r in caplog.records if r.getMessage() == "Contradiction check"]
    assert (log.paper_id, log.kept, log.dropped) == ("pa", 1, 0)
    assert agent.last_stats["contradiction_kept"] == 1


@pytest.mark.parametrize(
    "same_scope, conflict",
    [(False, True), (True, False), (False, False), (None, True), ("false", True),
     (True, "FALSE"), ("yes", True), (True, 1), ("true ", True)],
)
def test_contradiction_dropped_unless_both_flags_are_true(same_scope, conflict, caplog):
    agent = _agent("CONTRADICTS", _check(same_scope, conflict))
    with caplog.at_level(logging.INFO, logger="src.agents.comparator"):
        assert _run(agent) == []
    (log,) = [r for r in caplog.records if r.getMessage() == "Contradiction check"]
    assert (log.kept, log.dropped) == (0, 1)


@pytest.mark.parametrize(
    "same_scope, conflict",
    [("true", True), (True, "true"), ("TRUE", "True"), ("tRuE", "true")],
)
def test_true_strings_in_any_case_count_as_true(same_scope, conflict, caplog):
    agent = _agent("CONTRADICTS", _check(same_scope, conflict))
    with caplog.at_level(logging.INFO, logger="src.agents.comparator"):
        (edge,) = _run(agent)
    assert edge.type == "contradicts"
    (log,) = [r for r in caplog.records if r.getMessage() == "Contradiction check"]
    assert (log.kept, log.dropped) == (1, 0)


def test_false_strings_become_booleans():
    details = parse_check_details(_check("False", "TRUE"))
    assert (details["same_scope"], details["conflict"], details["keep"]) == (False, True, False)


@pytest.mark.parametrize("reply", ["not json", "[1, 2]"])
def test_unparseable_check_drops_edge_with_warning(reply, caplog):
    agent = _agent("CONTRADICTS", reply)
    with caplog.at_level(logging.WARNING, logger="src.agents.comparator"):
        assert _run(agent) == []
    assert any("Contradiction check failed" in r.getMessage() for r in caplog.records)


def test_truncated_check_drops_edge_with_warning(caplog):
    agent = _agent("CONTRADICTS", chat_response(_check(True, True), finish_reason="length"))
    with caplog.at_level(logging.WARNING, logger="src.agents.comparator"):
        assert _run(agent) == []
    assert any("Contradiction check failed" in r.getMessage() for r in caplog.records)


def test_other_relations_make_no_check_call():
    agent = _agent("SUPPORTS", _check(True, True))
    (edge,) = _run(agent)
    assert edge.type == "supports" and edge.check_reason == ""
    assert len(agent.requests) == 1


def test_budget_hit_during_check_keeps_other_edges_then_raises(monkeypatch):
    from src.agents.base_agent import BudgetExceededError
    from src.core.config import get_settings

    monkeypatch.setenv("RC_MAX_RUN_USD", "0.000001")
    get_settings.cache_clear()
    b2 = Claim(id="b2", paper_id="pb", text="Model M on task T is fast.", embedding=[1.0])
    rows = [[1, "CONTRADICTS", "ab", 0.9, "r"], [2, "SUPPORTS", "ab", 0.9, "r"]]
    agent = fake(ComparatorAgent)(responses=[lambda body: chat_response(json.dumps({"r": rows}))])
    yielded = []

    async def collect():
        async for edge in agent.compare_pairs([(A, B), (A, b2)], TITLES):
            yielded.append(edge)

    with pytest.raises(BudgetExceededError):
        asyncio.run(collect())
    assert [e.type for e in yielded] == ["supports"]
    assert len(agent.requests) == 1  # the check call was never sent


# ---------------------------------------------------------------------------
# Recorded drops and the contradiction_check_enabled switch
# ---------------------------------------------------------------------------


def _dropped() -> list[dict]:
    path = get_ledger().run_dir / "dropped_contradictions.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_dropped_contradiction_is_recorded_with_both_claims_and_the_check():
    agent = _agent("CONTRADICTS", _check(False, True, reason="different tasks"))
    assert _run(agent) == []
    (row,) = _dropped()
    assert row["drop"] == "check"
    assert (row["claim_a_id"], row["claim_b_id"]) == ("a1", "b1")
    assert (row["claim_a_text"], row["claim_b_text"]) == (A.text, B.text)
    assert (row["paper_a_title"], row["paper_b_title"]) == ("Invented paper one", "Invented paper two")
    assert (row["comparator_strength"], row["comparator_reason"]) == (0.9, "loss L on task T")
    assert (row["scope_a"], row["scope_b"]) == ("M on T", "M on T")
    assert (row["same_scope"], row["conflict"], row["reason"]) == (False, True, "different tasks")
    assert row["error"] is None


def test_kept_contradiction_and_other_relations_record_nothing():
    _run(_agent("CONTRADICTS", _check(True, True)))
    _run(_agent("SUPPORTS", _check(False, False)))
    assert _dropped() == []


def test_failed_check_is_recorded_as_check_failed():
    agent = _agent("CONTRADICTS", "not json")
    assert _run(agent) == []
    (row,) = _dropped()
    assert row["drop"] == "check_failed" and row["error"]
    assert row["same_scope"] is None and row["scope_a"] is None


def test_check_skipped_at_the_spend_cap_is_recorded(monkeypatch):
    from src.agents.base_agent import BudgetExceededError
    from src.core.config import get_settings

    monkeypatch.setenv("RC_MAX_RUN_USD", "0.000001")
    get_settings.cache_clear()
    rows = [[1, "CONTRADICTS", "ab", 0.9, "r"]]
    agent = fake(ComparatorAgent)(responses=[lambda body: chat_response(json.dumps({"r": rows}))])

    async def collect():
        return [e async for e in agent.compare_pairs([(A, B)], TITLES)]

    with pytest.raises(BudgetExceededError):
        asyncio.run(collect())
    (row,) = _dropped()
    assert row["drop"] == "budget_skipped" and row["reason"] is None


def test_disabled_check_writes_contradictions_without_a_check_call(monkeypatch):
    from src.core.config import get_settings

    assert get_settings().contradiction_check_enabled is True
    monkeypatch.setenv("RC_CONTRADICTION_CHECK_ENABLED", "false")
    get_settings.cache_clear()
    agent = _agent("CONTRADICTS", _check(False, False))
    (edge,) = _run(agent)
    assert edge.type == "contradicts" and edge.check_reason == ""
    assert len(agent.requests) == 1
    assert _dropped() == []
    assert "contradiction_dropped" not in agent.last_stats


def test_check_details_include_both_scopes():
    details = parse_check_details(_check(True, True))
    assert (details["scope_a"], details["scope_b"]) == ("M on T", "M on T")
