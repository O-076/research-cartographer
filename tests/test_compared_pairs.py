"""compared_pairs.jsonl and candidates_cut.jsonl (fake client, invented claims)."""

import asyncio
import json
import re

import pytest

from src.agents.base_agent import BudgetExceededError
from src.agents.comparator import (
    _CONTRADICTION_CHECK_PROMPT,
    CANDIDATES_CUT_FILE,
    COMPARED_PAIRS_FILE,
    ComparatorAgent,
)
from src.core.config import get_settings
from src.core.ledger import get_ledger
from src.graph.schema import Claim
from tests import test_request_pins as pins
from tests.fakes import chat_response, fake
from tests.fixtures import corpus

_PAIR = re.compile(r"Pair (\d+)\nA paper: .*?\nA claim: <claim>(.*?)</claim>", re.S)
_CHECK_A = re.compile(r"Claim A: <claim>(.*?)</claim>")
TITLES = {"pn": "Invented new paper", "po": "Invented older paper"}


def _set_env(monkeypatch, **values: str) -> None:
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


def _rows(name: str) -> list[dict]:
    path = get_ledger().run_dir / name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _text(claim_id: str) -> str:
    return f"Invented claim {claim_id} about widget folding."


def _claim(claim_id: str, paper_id: str, vector: list[float], kind: str = "finding") -> Claim:
    return Claim(id=claim_id, paper_id=paper_id, text=_text(claim_id), embedding=vector, kind=kind)


def _one_hot(i: int, n: int = 8) -> list[float]:
    return [1.0 if j == i else 0.0 for j in range(n)]


# Reply row per new claim number; a missing number is left out of the reply.
ROWS = {
    1: ["SUPPORTS", "ab", 0.9, "r1"],
    3: ["NONE"],
    4: ["SUPPORTS", "sideways", 0.9, "r4"],
    5: ["EXTENDS", "ba", 0.1, "r5"],
    6: ["CONTRADICTS", "ab", 0.8, "r6"],
    7: ["CONTRADICTS", "ba", 0.8, "r7"],
}


def _reply(body: dict) -> dict:
    system, user = (m["content"] for m in body["messages"])
    if system == _CONTRADICTION_CHECK_PROMPT:
        keep = _CHECK_A.search(user).group(1) in (_text("n7"), _text("e7"))
        return chat_response(json.dumps(
            {"scope_a": "s", "scope_b": "s", "same_scope": True, "conflict": keep, "reason": "c"}
        ))
    rows = []
    for number, text_a in _PAIR.findall(user):
        index = int(text_a.split()[2][1:])
        if index in ROWS:
            rows.append([int(number), *ROWS[index]])
    return chat_response(json.dumps({"r": rows}))


def _run(agent, new, existing, titles=TITLES):
    async def collect():
        return [e async for e in agent.run(new, existing, titles=titles)]

    return asyncio.run(collect())


def _seven_pairs():
    new = [_claim(f"n{i}", "pn", _one_hot(i)) for i in range(1, 8)]
    old = [_claim(f"e{i}", "po", _one_hot(i), kind="background") for i in range(1, 8)]
    return new, old


def test_every_sent_pair_is_logged_once_with_its_outcome():
    new, old = _seven_pairs()
    agent = fake(ComparatorAgent)(responses=[_reply])
    edges = _run(agent, new, old)

    assert sorted(e.type for e in edges) == ["contradicts", "supports"]
    rows = _rows(COMPARED_PAIRS_FILE)
    assert sorted((r["claim_a_id"], r["claim_b_id"]) for r in rows) == [
        (f"n{i}", f"e{i}") for i in range(1, 8)
    ]
    by_claim = {r["claim_a_id"]: r for r in rows}
    assert {k: r["outcome"] for k, r in by_claim.items()} == {
        "n1": "supports",
        "n2": "omitted",
        "n3": "model_none",
        "n4": "validation",
        "n5": "strength_filter",
        "n6": "dropped_by_check",
        "n7": "contradicts",
    }
    one = by_claim["n1"]
    assert (one["strength"], one["direction"], one["reason"]) == (0.9, "ab", "r1")
    assert (one["paper_a_id"], one["paper_b_id"]) == ("pn", "po")
    assert (one["paper_a_title"], one["paper_b_title"]) == (TITLES["pn"], TITLES["po"])
    assert (one["claim_a_text"], one["claim_b_text"]) == (_text("n1"), _text("e1"))
    assert (one["claim_a_kind"], one["claim_b_kind"]) == ("finding", "background")
    assert by_claim["n7"]["direction"] == "ba"
    assert by_claim["n4"]["detail"] == "bad direction"
    assert by_claim["n5"]["strength"] == 0.1
    assert by_claim["n6"]["detail"] == "same_scope=true conflict=false: c"
    assert by_claim["n3"]["strength"] is None and by_claim["n2"]["detail"]
    # The run() path always knows the similarity.
    assert all(isinstance(r["cosine"], float) and r["cosine"] == 1.0 for r in rows)
    assert all(r["batch"] == 1 for r in rows)
    assert _rows(CANDIDATES_CUT_FILE) == []


def test_failed_batch_is_logged_as_batch_failed():
    def boom(body):
        raise ValueError("invented failure")

    new, old = _seven_pairs()
    agent = fake(ComparatorAgent)(responses=[boom])
    assert _run(agent, new[:2], old[:2]) == []
    rows = _rows(COMPARED_PAIRS_FILE)
    assert [r["outcome"] for r in rows] == ["batch_failed", "batch_failed"]
    assert "invented failure" in rows[0]["detail"]


def test_spend_cap_before_sending_logs_budget_skipped(monkeypatch):
    _set_env(monkeypatch, RC_MAX_RUN_USD="0")
    new, old = _seven_pairs()
    agent = fake(ComparatorAgent)(responses=[_reply])
    with pytest.raises(BudgetExceededError):
        _run(agent, new[:3], old[:3])
    assert agent.requests == []
    rows = _rows(COMPARED_PAIRS_FILE)
    assert len(rows) == 3 and {r["outcome"] for r in rows} == {"budget_skipped"}


def test_spend_cap_during_check_logs_budget_skipped(monkeypatch):
    _set_env(monkeypatch, RC_MAX_RUN_USD="0.000001")
    new, old = _seven_pairs()
    agent = fake(ComparatorAgent)(responses=[_reply])
    with pytest.raises(BudgetExceededError):
        _run(agent, [new[0], new[5]], [old[0], old[5]])
    by_claim = {r["claim_a_id"]: r["outcome"] for r in _rows(COMPARED_PAIRS_FILE)}
    assert by_claim == {"n1": "supports", "n6": "budget_skipped"}


def test_compare_pairs_path_leaves_cosine_null():
    new, old = _seven_pairs()
    agent = fake(ComparatorAgent)(responses=[_reply])

    async def collect():
        return [e async for e in agent.compare_pairs([(new[0], old[0])], TITLES)]

    asyncio.run(collect())
    (row,) = _rows(COMPARED_PAIRS_FILE)
    assert row["outcome"] == "supports" and row["cosine"] is None


def _empty(body: dict) -> dict:
    return chat_response(json.dumps({"r": []}))


def test_top_k_and_call_cap_cuts_are_logged_with_their_reason(monkeypatch):
    _set_env(
        monkeypatch,
        RC_COMPARATOR_TOP_K="1",
        RC_COMPARATOR_PAIRS_PER_CALL="1",
        RC_COMPARATOR_MAX_CALLS="1",
    )
    new = [_claim("n1", "pn", [1.0, 0.0, 0.0]), _claim("n2", "pn", [0.0, 1.0, 0.0])]
    old = [
        _claim("e1", "po", [1.0, 0.0, 0.0]),
        _claim("e2", "po", [0.0, 1.0, 0.0]),
        _claim("e3", "po", [0.9, 0.43589, 0.0]),
    ]
    agent = fake(ComparatorAgent)(responses=[_empty])
    _run(agent, new, old)

    cut = {(r["claim_a_id"], r["claim_b_id"]): r for r in _rows(CANDIDATES_CUT_FILE)}
    assert {k: r["reason"] for k, r in cut.items()} == {
        ("n1", "e3"): "top_k",
        ("n2", "e2"): "call_cap",
        ("n2", "e3"): "top_k",
    }
    assert cut[("n2", "e2")]["cosine"] == pytest.approx(1.0)
    assert cut[("n1", "e3")]["cosine"] == pytest.approx(0.9, abs=1e-4)
    assert (cut[("n1", "e3")]["paper_a_id"], cut[("n1", "e3")]["paper_b_id"]) == ("pn", "po")
    compared = [(r["claim_a_id"], r["claim_b_id"]) for r in _rows(COMPARED_PAIRS_FILE)]
    assert compared == [("n1", "e1")]


def test_pair_cut_from_one_top_k_but_selected_from_the_other_is_only_compared(monkeypatch):
    _set_env(monkeypatch, RC_COMPARATOR_TOP_K="1")
    x = _claim("x", "p1", [1.0, 0.0, 0.0])
    y = _claim("y", "p2", [0.8, 0.6, 0.0])
    z = _claim("z", "p3", [1.0, 0.0, 0.0])
    agent = fake(ComparatorAgent)(responses=[_empty])
    # x keeps z and cuts y; y then keeps x, so the pair x-y is selected.
    _run(agent, [x, y], [x, y, z], titles={})

    compared = {frozenset((r["claim_a_id"], r["claim_b_id"])) for r in _rows(COMPARED_PAIRS_FILE)}
    cut = {frozenset((r["claim_a_id"], r["claim_b_id"])) for r in _rows(CANDIDATES_CUT_FILE)}
    assert frozenset(("x", "y")) in compared
    assert frozenset(("x", "y")) not in cut
    assert compared == {frozenset(("x", "z")), frozenset(("x", "y"))}
    assert cut == {frozenset(("y", "z"))}
    assert not compared & cut


def test_request_bodies_match_the_pins_while_the_log_is_written():
    agent = fake(ComparatorAgent)(responses=[pins._reply])

    async def collect():
        return [
            e async for e in agent.run(
                corpus.claims("paper-A"), corpus.others("paper-A"), titles=pins.TITLES
            )
        ]

    edges = asyncio.run(collect())
    assert pins._digests(agent.requests) == pins.RUN_DIGESTS
    rows = _rows(COMPARED_PAIRS_FILE)
    sent = sum(r["body"]["messages"][1]["content"].count("Pair ") for r in agent.requests
               if r["body"]["messages"][0]["content"] != _CONTRADICTION_CHECK_PROMPT)
    assert rows and len(rows) == sent
    assert sorted(r["outcome"] for r in rows if r["outcome"] in ("supports", "contradicts")) == (
        sorted(e.type for e in edges)
    )
