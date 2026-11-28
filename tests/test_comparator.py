"""Comparator: stable edge ids, compact numbered replies, end-to-end on the synthetic corpus."""

import asyncio
import hashlib
import json
import logging
import re
import uuid

import pytest

from src.agents.comparator import (
    _SYSTEM_PROMPT,
    ComparatorAgent,
    _edge_id,
    build_user_message,
    classify_rows,
    parse_compact_reply,
)
from src.agents.base_agent import LLMResponseError
from src.core.config import get_settings
from src.core.ledger import get_ledger
from tests.fakes import chat_response, fake
from tests.fixtures import corpus

_PAIR = re.compile(
    r"Pair (\d+)\nA paper: <title>(.*?)</title>\nA claim: <claim>(.*?)</claim>\n"
    r"B paper: <title>(.*?)</title>\nB claim: <claim>(.*?)</claim>",
    re.S,
)
_ID_BY_TEXT = {c.text: c.id for c in corpus.claims()}
TITLES = {"paper-A": "Paper A title", "paper-B": "Paper B title", "paper-C": "Paper C title"}


def _pairs(body: dict) -> list[tuple[int, str, str]]:
    """Return (pair number, claim A id, claim B id) for each pair in a request."""
    return [
        (int(n), _ID_BY_TEXT[a], _ID_BY_TEXT[b])
        for n, _ta, a, _tb, b in _PAIR.findall(body["messages"][1]["content"])
    ]


def _is_compare(request: dict) -> bool:
    return request["body"]["messages"][0]["content"] == _SYSTEM_PROMPT


def _reply(rows: list) -> dict:
    return chat_response(json.dumps({"r": rows}))


def _fake_llm(body: dict) -> dict:
    """Answer each numbered pair from corpus.LLM_VERDICTS; confirm contradictions."""
    if not _is_compare({"body": body}):
        return chat_response(
            json.dumps({"same_scope": True, "conflict": True, "reason": "check ok"})
        )
    rows = []
    for number, a, b in _pairs(body):
        relationship, strength = corpus.LLM_VERDICTS[(a, b)]
        rows.append([number, relationship.upper(), "ab", strength, "fixture reason"])
    return _reply(rows)


async def _collect(agent: ComparatorAgent) -> list:
    return [
        e
        async for e in agent.run(
            corpus.claims("paper-A"), corpus.others("paper-A"), titles=TITLES
        )
    ]


def _comparator(responses) -> ComparatorAgent:
    return fake(ComparatorAgent)(responses=responses)


def test_edge_id_is_stable_uuid5():
    first = _edge_id("A1", "supports", "B1")
    assert first == _edge_id("A1", "supports", "B1")
    assert uuid.UUID(first).version == 5
    assert first == str(
        uuid.uuid5(uuid.NAMESPACE_URL, "research-cartographer:edge:A1:supports:B1")
    )


def test_edge_id_depends_on_direction_and_type():
    ids = {
        _edge_id("A1", "supports", "B1"),
        _edge_id("B1", "supports", "A1"),
        _edge_id("A1", "contradicts", "B1"),
    }
    assert len(ids) == 3


def test_comparator_end_to_end_on_corpus(monkeypatch):
    monkeypatch.setenv("RC_COMPARATOR_PAIRS_PER_CALL", "2")
    get_settings.cache_clear()
    agent = _comparator([_fake_llm])

    edges = asyncio.run(_collect(agent))

    # NONE rows are dropped, and strength below comparator_min_edge_strength too.
    assert {(e.source_claim_id, e.type, e.target_claim_id) for e in edges} == (
        corpus.EXPECTED_EDGES
    )
    for edge in edges:
        assert edge.id == _edge_id(edge.source_claim_id, edge.type, edge.target_claim_id)
        assert edge.reasoning == "fixture reason"
        assert edge.check_reason == ("check ok" if edge.type == "contradicts" else "")

    # Batches by paper pair at 2 per call: (A,B) has 3 pairs, (A,C) has 2.
    compare = [r for r in agent.requests if _is_compare(r)]
    assert len(compare) == 3
    sent = sorted((a, b) for r in compare for _, a, b in _pairs(r["body"]))
    assert sent == sorted((n, e) for n, e, _ in corpus.EXPECTED_PAIRS)
    for request in compare:
        numbers = [n for n, _, _ in _pairs(request["body"])]
        assert numbers == list(range(1, len(numbers) + 1))

    rows = [
        json.loads(line)
        for line in get_ledger().usage_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["agent"] for r in rows if r["purpose"] == "compare_pairs"] == ["comparator"] * 3
    assert {r["paper_id"] for r in rows} == {"paper-A"}


def test_requests_carry_no_claim_ids_and_identical_system_prompt(monkeypatch):
    monkeypatch.setenv("RC_COMPARATOR_PAIRS_PER_CALL", "1")
    get_settings.cache_clear()
    agent = _comparator([lambda body: _reply([])])
    asyncio.run(_collect(agent))

    assert len(agent.requests) == len(corpus.EXPECTED_PAIRS)
    for request in agent.requests:
        system, user = request["body"]["messages"]
        assert system == {"role": "system", "content": _SYSTEM_PROMPT}
        assert user["role"] == "user"
        for claim_id in _ID_BY_TEXT.values():
            assert not re.search(rf"\b{claim_id}\b", user["content"])
        assert "paper-A" not in user["content"]
        assert "Paper A title" in user["content"]
        assert request["body"]["response_format"] == {"type": "json_object"}


def test_system_prompt_has_no_edge_seeking_text():
    assert "connect the graph" not in _SYSTEM_PROMPT
    assert _SYSTEM_PROMPT.startswith("You compare pairs of claims")
    assert _SYSTEM_PROMPT.endswith('return {"r": []}.')


def test_max_completion_tokens_scale_with_batch(monkeypatch):
    monkeypatch.setenv("RC_COMPARATOR_PAIRS_PER_CALL", "2")
    get_settings.cache_clear()
    agent = _comparator([lambda body: _reply([])])
    asyncio.run(_collect(agent))
    limits = sorted(r["body"]["max_completion_tokens"] for r in agent.requests)
    assert limits == [40 * 1 + 4000, 40 * 2 + 4000, 40 * 2 + 4000]


def test_max_completion_tokens_base_is_50_with_effort_none(monkeypatch):
    monkeypatch.setenv("RC_COMPARATOR_PAIRS_PER_CALL", "2")
    monkeypatch.setenv("RC_REASONING_EFFORT_COMPARATOR", "none")
    get_settings.cache_clear()
    agent = _comparator([lambda body: _reply([])])
    asyncio.run(_collect(agent))
    limits = sorted(r["body"]["max_completion_tokens"] for r in agent.requests)
    assert limits == [40 * 1 + 50, 40 * 2 + 50, 40 * 2 + 50]


def test_direction_ba_makes_claim_b_the_source():
    def reply(body: dict) -> dict:
        return _reply([[n, "SUPPORTS", "ba", 0.9, "r"] for n, _, _ in _pairs(body)])

    edges = asyncio.run(_collect(_comparator([reply])))
    assert {(e.source_claim_id, e.target_claim_id) for e in edges} == {
        (e, n) for n, e, _ in corpus.EXPECTED_PAIRS
    }


def test_build_user_message_numbers_pairs_from_one():
    claims = {c.id: c for c in corpus.claims()}
    batch = [(claims["A2"], claims["B2"], 0.8), (claims["A1"], claims["B2"], 0.6)]
    message = build_user_message(batch, {"paper-A": "TA"})
    found = _PAIR.findall(message)
    assert [(n, ta, tb) for n, ta, _a, tb, _b in found] == [
        ("1", "TA", "Untitled"),
        ("2", "TA", "Untitled"),
    ]


@pytest.mark.parametrize(
    "row",
    [
        [0, "SUPPORTS", "ab", 0.9, "r"],  # pair numbers start at 1
        [3, "SUPPORTS", "ab", 0.9, "r"],  # past the batch
        [-1, "SUPPORTS", "ab", 0.9, "r"],
        ["1", "SUPPORTS", "ab", 0.9, "r"],  # not an int
        [True, "SUPPORTS", "ab", 0.9, "r"],
        [1.0, "SUPPORTS", "ab", 0.9, "r"],
        [1, "RELATED", "ab", 0.9, "r"],  # unknown relation
        [1, None, "ab", 0.9, "r"],
        [1, "SUPPORTS", "a_to_b", 0.9, "r"],  # letters "atob"
        [1, "SUPPORTS", "ac", 0.9, "r"],
        [1, "SUPPORTS", "", 0.9, "r"],
        [1, "SUPPORTS", None, 0.9, "r"],
        [1, "SUPPORTS", "ab", 1.5, "r"],  # strength out of range
        [1, "SUPPORTS", "ab", -0.1, "r"],
        [1, "SUPPORTS", "ab", "1.5", "r"],
        [1, "SUPPORTS", "ab", "high", "r"],
        [1, "SUPPORTS", "ab", "", "r"],
        [1, "SUPPORTS", "ab", float("nan"), "r"],
        [1, "SUPPORTS", "ab", "nan", "r"],
        [1, "SUPPORTS", "ab", "inf", "r"],
        [1, "SUPPORTS", "ab", True, "r"],
        [1, "SUPPORTS", "ab", None, "r"],
        [1, "SUPPORTS", "ab", 0.9],  # wrong shape
        {"n": 1},
    ],
)
def test_parser_rejects_bad_rows(row):
    verdicts, rejected = parse_compact_reply(json.dumps({"r": [row]}), n_pairs=2)
    assert verdicts == [] and rejected == 1


@pytest.mark.parametrize(
    "relation, direction, strength, expected",
    [
        ("SUPPORTS", "ab", 0.74, ("SUPPORTS", "ab", 0.74)),
        (" supports ", "ab", 0.74, ("SUPPORTS", "ab", 0.74)),
        ("Extends", "ba", 1, ("EXTENDS", "ba", 1.0)),
        ("REFINES", "ab", 0, ("REFINES", "ab", 0.0)),
        ("SUPPORTS", "ab", "0.74", ("SUPPORTS", "ab", 0.74)),
        ("SUPPORTS", "ab", " 0.74 ", ("SUPPORTS", "ab", 0.74)),
        ("SUPPORTS", "ab", "1", ("SUPPORTS", "ab", 1.0)),
        ("SUPPORTS", "a b", 0.9, ("SUPPORTS", "ab", 0.9)),
        ("SUPPORTS", "A_B", 0.9, ("SUPPORTS", "ab", 0.9)),
        ("SUPPORTS", "a->b", 0.9, ("SUPPORTS", "ab", 0.9)),
        ("SUPPORTS", "AB", 0.9, ("SUPPORTS", "ab", 0.9)),
        ("SUPPORTS", "B -> A", 0.9, ("SUPPORTS", "ba", 0.9)),
    ],
)
def test_parser_accepts_harmless_format_variations(relation, direction, strength, expected):
    row = [1, relation, direction, strength, " r "]
    (result,) = classify_rows(json.dumps({"r": [row]}), n_pairs=2)
    assert result.status == "accepted" and result.row == row
    v = result.verdict
    assert (v.relation, v.direction, v.strength) == expected
    assert type(v.strength) is float and v.reason == "r"


@pytest.mark.parametrize(
    "row",
    [
        [2, "NONE"],
        [2, " none "],
        [2, "None", "-", "high"],
        [2, "NONE", None, None, None, "extra"],
        [9, "NONE"],  # bad pair number, still NONE
        ["x", "NONE", "ab", 0.0, "r"],
    ],
)
def test_any_none_row_counts_as_model_none(row):
    (result,) = classify_rows(json.dumps({"r": [row]}), n_pairs=2)
    assert result.status == "none" and result.reason == ""
    assert result.pair_number == (2 if row[0] == 2 else None)
    assert parse_compact_reply(json.dumps({"r": [row]}), n_pairs=2) == ([], 0)


# sha256 of each request body (json.dumps, sort_keys=True) for the synthetic
# corpus run, captured on master before the parser accepted format variations.
_MASTER_BODY_HASHES = sorted([
    "42b9b974e0ca2da60c5767ce58ef4a9114d20555e311b262709e4e5473076d8a",
    "1e251f01ea1bee042e7f5e25e8e0b6c42a3c7b250307862507e23786b1dbb0d5",
    "4dcc6932c6b1e54cf1a66975ea5df73de0628808e500d9489556d526a75c9020",
])


_MODEL_NAME_RULE = (
    " Different model names alone do not make the setting different when both "
    "claims are about the same component or training choice, such as an "
    "objective, a layer or a data setting, evaluated on comparable tasks."
)


def test_request_bodies_unchanged(monkeypatch):
    # Effort unset reproduces the bodies captured above. The contradiction
    # check body differs only by the model-name rule added to its prompt.
    monkeypatch.setenv("RC_REASONING_EFFORT_COMPARATOR", "")
    get_settings.cache_clear()
    agent = _comparator([_fake_llm])
    asyncio.run(_collect(agent))
    bodies = [r["body"] for r in agent.requests]
    for body in bodies:
        system = body["messages"][0]
        if system["content"] != _SYSTEM_PROMPT:
            assert _MODEL_NAME_RULE in system["content"]
            system["content"] = system["content"].replace(_MODEL_NAME_RULE, "")
    hashes = sorted(
        hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest() for b in bodies
    )
    assert hashes == _MASTER_BODY_HASHES


def test_parser_accepts_valid_rows_skips_none_and_rejects_repeats():
    raw = json.dumps(
        {
            "r": [
                [1, "CONTRADICTS", "ab", 0.8, "same model"],
                [2, "NONE", "ab", 0.0, "unrelated"],
                [1, "SUPPORTS", "ab", 0.9, "repeat of pair 1"],
                [2, "EXTENDS", "ba", 1, "new task"],
            ]
        }
    )
    verdicts, rejected = parse_compact_reply(raw, n_pairs=2)
    assert [(v.pair_number, v.relation, v.direction, v.strength) for v in verdicts] == [
        (1, "CONTRADICTS", "ab", 0.8),
        (2, "EXTENDS", "ba", 1.0),
    ]
    assert rejected == 1


@pytest.mark.parametrize("raw", ["not json", "[]", '{"edges": []}', '{"r": {}}'])
def test_parser_raises_on_wrong_top_level(raw):
    with pytest.raises(LLMResponseError):
        parse_compact_reply(raw, n_pairs=1)


def test_one_warning_per_batch_with_rejected_count(monkeypatch, caplog):
    monkeypatch.setenv("RC_COMPARATOR_PAIRS_PER_CALL", "1")
    get_settings.cache_clear()
    rows = [[2, "SUPPORTS", "ab", 0.9, "r"], [1, "MAYBE", "ab", 0.9, "r"]]
    agent = _comparator([lambda body: _reply(rows)])
    with caplog.at_level(logging.WARNING, logger="src.agents.comparator"):
        edges = asyncio.run(_collect(agent))

    assert edges == []
    warnings = [r for r in caplog.records if r.getMessage() == "Comparator reply rows rejected"]
    assert len(warnings) == len(agent.requests) == len(corpus.EXPECTED_PAIRS)
    assert all(w.rejected == 2 for w in warnings)


def test_comparator_rerun_yields_same_edge_ids():
    first = asyncio.run(_collect(_comparator([_fake_llm])))
    second = asyncio.run(_collect(_comparator([_fake_llm])))
    assert {e.id for e in first} == {e.id for e in second}


def test_comparator_skips_batch_on_unparseable_reply():
    agent = _comparator([chat_response("not json at all")])
    assert asyncio.run(_collect(agent)) == []


def test_comparator_nothing_to_compare_makes_no_calls():
    agent = _comparator([lambda body: _reply([])])

    async def collect():
        return [e async for e in agent.run(corpus.claims("paper-A"), [])]

    assert asyncio.run(collect()) == [] and agent.requests == []


def test_compare_pairs_batches_by_paper_pair_on_the_same_path():
    claims = {c.id: c for c in corpus.claims()}
    pairs = [(claims["A1"], claims["B1"]), (claims["A3"], claims["C1"])]
    agent = _comparator([_fake_llm])

    async def collect():
        return [e async for e in agent.compare_pairs(pairs, TITLES)]

    edges = asyncio.run(collect())
    assert ("A1", "replicates", "B1") in {
        (e.source_claim_id, e.type, e.target_claim_id) for e in edges
    }
    assert len([r for r in agent.requests if _is_compare(r)]) == 2


def test_classify_rows_names_each_rejection_reason():
    raw = json.dumps(
        {
            "r": [
                [1, "SUPPORTS", "ab", 0.9, "ok"],
                [9, "SUPPORTS", "ab", 0.9, "pair out of range"],
                [2, "MAYBE", "ab", 0.9, "relation"],
                [2, "EXTENDS", "a_to_b", 0.9, "direction"],
                [2, "EXTENDS", "ab", "high", "strength"],
                [1, "REFINES", "ab", 0.8, "repeat"],
                [2, "NONE", "ab", 0.0, "none"],
                [1, "SUPPORTS"],
            ]
        }
    )
    results = classify_rows(raw, n_pairs=2)
    assert [(r.pair_number, r.status, r.reason) for r in results] == [
        (1, "accepted", ""),
        (None, "rejected", "bad pair number"),
        (2, "rejected", "bad relation"),
        (2, "rejected", "bad direction"),
        (2, "rejected", "bad strength"),
        (1, "rejected", "duplicate"),
        (2, "none", ""),
        (None, "rejected", "other"),
    ]
    assert results[1].row == [9, "SUPPORTS", "ab", 0.9, "pair out of range"]
    verdicts, rejected = parse_compact_reply(raw, n_pairs=2)
    assert [v.pair_number for v in verdicts] == [1] and rejected == 6
