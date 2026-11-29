"""Replay of compared pairs through the Comparator path (fake client, invented claims)."""

import asyncio
import json
import re
from collections import Counter

import pytest

from scripts import replay_pairs
from src.agents.comparator import COMPARED_PAIRS_FILE, ComparatorAgent
from src.core.config import get_settings
from src.core.ledger import get_ledger
from src.eval import files
from tests.fakes import chat_response, fake

_PAIR = re.compile(r"Pair (\d+)\nA paper: .*?\nA claim: <claim>(.*?)</claim>", re.S)
COMPARED_FIELDS = (
    "timestamp", "batch", "outcome", "claim_a_id", "claim_b_id", "paper_a_id", "paper_b_id",
    "paper_a_title", "paper_b_title", "claim_a_text", "claim_b_text", "claim_a_kind",
    "claim_b_kind", "cosine", "strength", "direction", "reason", "detail",
)
# The original run sent 2 pairs per call. P2 and P3 share the title "Untitled".
# (claim A, claim B, paper B, batch, cosine)
PAIRS = [
    ("x1", "y1", "P2", 0, 0.71),
    ("x2", "y2", "P2", 0, 0.70),
    ("x3", "y3", "P2", 1, 0.60),
    ("x4", "z1", "P3", 2, 0.69),
]
# The fake Comparator's reply rows by claim A; x4 is left out of the reply.
ANSWERS = {"x1": ["SUPPORTS", "ab", 0.9], "x2": ["EXTENDS", "ba", 0.8], "x3": ["NONE"]}


def _text(claim_id):
    return f"Invented claim {claim_id} on widget folding."


def _row(a, b, paper_b, batch, cosine):
    return {
        "timestamp": "t", "batch": batch, "outcome": "model_none", "claim_a_id": a,
        "claim_b_id": b, "paper_a_id": "P1", "paper_b_id": paper_b,
        "paper_a_title": "Invented study Kappa", "paper_b_title": "Untitled",
        "claim_a_text": _text(a), "claim_b_text": _text(b), "claim_a_kind": "finding",
        "claim_b_kind": "design_choice", "cosine": cosine, "strength": None,
        "direction": None, "reason": None, "detail": "",
    }


def _original(tmp_path):
    rows = [_row(*p) for p in PAIRS]
    path = tmp_path / "orig" / "compared_pairs.jsonl"
    files.write_jsonl(path, [rows[2], rows[3], rows[0], rows[1]])  # completion order
    return path


def _claim_ids(user):
    return tuple(text.split()[2] for _, text in _PAIR.findall(user))


def _reply(body):
    _, user = (m["content"] for m in body["messages"])
    rows = [
        [int(number), *ANSWERS[text.split()[2]], f"reason {text.split()[2]}"]
        for number, text in _PAIR.findall(user)
        if text.split()[2] in ANSWERS
    ]
    return chat_response(json.dumps({"r": rows}))


def _set_env(monkeypatch, **values):
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


def _replay(rows, label="base"):
    agent = fake(ComparatorAgent)(responses=[_reply])

    async def go():
        try:
            return await replay_pairs.replay(agent, rows, get_ledger(), label)
        finally:
            await agent.close()

    return (agent, *asyncio.run(go()))


def test_replay_sends_the_original_batches(tmp_path, monkeypatch):
    _set_env(monkeypatch, RC_COMPARATOR_PAIRS_PER_CALL="2")
    agent, *_ = _replay(replay_pairs.load_compared(_original(tmp_path)))
    sent = sorted(_claim_ids(r["body"]["messages"][1]["content"]) for r in agent.requests)
    # P2 and P3 share a title but stay in separate batches, as in the run.
    assert sent == [("x1", "x2"), ("x3",), ("x4",)]


def test_replay_file_has_compared_fields_and_original_ids(tmp_path, monkeypatch):
    _set_env(monkeypatch, RC_COMPARATOR_PAIRS_PER_CALL="2")
    _, replayed, unlogged, stopped = _replay(replay_pairs.load_compared(_original(tmp_path)))
    assert (unlogged, stopped) == ([], None)
    assert all(tuple(row) == COMPARED_FIELDS for row in replayed)
    by_a = {row["claim_a_id"]: row for row in replayed}
    x1, x2 = by_a["x1"], by_a["x2"]
    assert (x1["outcome"], x1["direction"], x1["strength"], x1["reason"]) == (
        "supports", "ab", 0.9, "reason x1"
    )
    assert (x1["claim_b_id"], x1["paper_a_id"], x1["paper_b_id"]) == ("y1", "P1", "P2")
    assert (x1["claim_a_kind"], x1["claim_b_kind"], x1["cosine"]) == (
        "finding", "design_choice", 0.71
    )
    assert (x2["outcome"], x2["direction"]) == ("extends", "ba")
    assert (by_a["x3"]["outcome"], by_a["x4"]["outcome"]) == ("model_none", "omitted")
    run_dir = get_ledger().run_dir
    assert files.read_jsonl(run_dir / "replay_base.jsonl") == replayed
    own = files.read_jsonl(run_dir / COMPARED_PAIRS_FILE)
    assert tuple(own[0]) == COMPARED_FIELDS
    assert {row["claim_a_id"] for row in own} == {f"P0000{n}:a" for n in range(1, 5)}


def test_an_environment_change_changes_outcomes(tmp_path, monkeypatch):
    _set_env(monkeypatch, RC_COMPARATOR_MIN_EDGE_STRENGTH="0.85")
    _, replayed, _, _ = _replay(replay_pairs.load_compared(_original(tmp_path)), "strict")
    by_a = {row["claim_a_id"]: row["outcome"] for row in replayed}
    assert (by_a["x1"], by_a["x2"]) == ("supports", "strength_filter")


def test_existing_comparator_log_stops_the_replay(tmp_path):
    run_dir = get_ledger().run_dir
    run_dir.mkdir(parents=True)
    (run_dir / COMPARED_PAIRS_FILE).write_text("{}\n")
    with pytest.raises(replay_pairs.ReplayError, match="already exists"):
        _replay(replay_pairs.load_compared(_original(tmp_path)))


def test_budget_stop_still_writes_every_pair(tmp_path, monkeypatch):
    _set_env(monkeypatch, RC_MAX_RUN_USD="0.0001", RC_COMPARATOR_CONCURRENCY="1",
             RC_COMPARATOR_PAIRS_PER_CALL="2")
    _, replayed, unlogged, stopped = _replay(replay_pairs.load_compared(_original(tmp_path)))
    assert stopped is not None
    assert len(replayed) == 4 and unlogged == []
    assert Counter(row["outcome"] for row in replayed)["budget_skipped"] >= 1


def _export(tmp_path):
    export = tmp_path / "export"
    files.write_jsonl(export / COMPARED_PAIRS_FILE, [_row(*p) for p in PAIRS])
    files.write_jsonl(export / "candidates_cut.jsonl", [
        {"claim_a_id": "x5", "claim_b_id": "y5", "paper_a_id": "P1", "paper_b_id": "P2",
         "cosine": 0.36, "reason": "top_k"},
    ])
    claims = [
        {"id": cid, "paper_id": paper, "paper_title": title, "text": _text(cid), "kind": "finding"}
        for cid, paper, title in (("x5", "P1", "Invented study Kappa"), ("y5", "P2", ""))
    ]
    files.write_csv(export / "claims.csv", files.CLAIM_COLUMNS, claims)
    return export


def test_key_file_resolves_compared_and_cut_pairs(tmp_path):
    export = _export(tmp_path)
    sample = tmp_path / "sample"
    keys = [{"item": "K01", "claim_a_id": "x5", "claim_b_id": "y5"},
            {"item": "K02", "claim_a_id": "y1", "claim_b_id": "x1"}]
    files.write_csv(sample / "key_cut_sample.csv", ("item", "claim_a_id", "claim_b_id"), keys)
    (sample / "sample_manifest.json").write_text(json.dumps({"export_dir": str(export)}))
    key_path = sample / "key_cut_sample.csv"
    rows = replay_pairs.load_key_pairs(key_path, replay_pairs.resolve_export(key_path, None))
    by_item = replay_pairs.to_items(replay_pairs.order_rows(rows))
    assert list(by_item) == ["K02", "K01"]
    assert (by_item["K02"]["claim_a_id"], by_item["K02"]["cosine"]) == ("x1", 0.71)
    cut = by_item["K01"]
    assert (cut["batch"], cut["claim_b_text"], cut["paper_b_title"], cut["cosine"]) == (
        None, _text("y5"), "Untitled", 0.36
    )
    items = replay_pairs.score_dev_items(by_item)
    assert items[1]["claim_a"] == {
        "paper": "Invented study Kappa", "paper_id": "P1", "text": _text("x5")
    }


def test_claim_keys_and_unknown_pairs_cannot_be_replayed(tmp_path):
    export = _export(tmp_path)
    key_path = tmp_path / "key_claims_sample.csv"
    files.write_csv(key_path, ("item", "claim_a_id", "claim_b_id"),
                    [{"item": "C01", "claim_a_id": "", "claim_b_id": ""}])
    with pytest.raises(replay_pairs.ReplayError, match="C01"):
        replay_pairs.load_key_pairs(key_path, export)
    files.write_csv(key_path, ("item", "claim_a_id", "claim_b_id"),
                    [{"item": "R01", "claim_a_id": "x9", "claim_b_id": "y9"}])
    with pytest.raises(replay_pairs.ReplayError, match="R01"):
        replay_pairs.load_key_pairs(key_path, export)
    with pytest.raises(replay_pairs.ReplayError, match="--export"):
        replay_pairs.resolve_export(key_path, None)
