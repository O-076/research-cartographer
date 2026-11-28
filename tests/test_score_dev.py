"""Dev scoring harness on a 6-pair synthetic set with known answers (fake client)."""

import asyncio
import csv
import json
import re

import pytest

from scripts import dev_common, score_dev
from src.agents.comparator import _CONTRADICTION_CHECK_PROMPT, ComparatorAgent
from src.core.ledger import get_ledger
from tests.fakes import chat_response, fake

P1, P2 = "Invented study on model Kappa", "Invented study on model Lambda"

# item: (stratum, gold_relations, gold_direction, claim A text, claim B text)
ITEMS = {
    "S1": ("SUPPORTS", ["NONE"], None, "Kappa scores 80 on set R.", "Lambda scores 75 on set R."),
    "S2": ("SUPPORTS", ["NONE"], None, "Kappa uses 12 layers.", "Lambda trains for 3 days."),
    "S3": ("SUPPORTS", ["SUPPORTS"], "a_to_b", "Warmup helps Kappa on R.", "Warmup helps Kappa-like models on R."),
    "S4": ("SUPPORTS", ["EXTENDS", "REFINES"], None, "Pruning works for Kappa.", "Pruning Kappa works only above 1B."),
    "C1": ("CONTRADICTS", ["NONE"], None, "Loss Q helps Kappa.", "Loss Q helps Lambda on set S."),
    "C2": ("CONTRADICTS", ["CONTRADICTS"], "a_to_b", "Dropout aids Kappa on R.", "Removing dropout from Kappa on R is better."),
}
# What the fake Comparator answers for each item, by claim A text.
ANSWERS = {
    "S1": ["SUPPORTS", "ab", 0.7],  # false edge
    "S3": ["SUPPORTS", "ab", 0.9],  # real, direction correct
    "S4": ["REFINES", "ba", 0.8],  # real, gold has no direction
    "C1": ["CONTRADICTS", "ab", 0.8],  # check confirms: false edge
    "C2": ["CONTRADICTS", "ab", 0.9],  # check rejects: becomes NONE
}
CHECK_KEEPS = {"C1"}
SAMPLING = {"plan": {"SUPPORTS": 4, "CONTRADICTS": 2},
            "stratum_totals": {"SUPPORTS": 40, "CONTRADICTS": 4}}

_PAIR = re.compile(r"Pair (\d+)\nA paper: .*?\nA claim: <claim>(.*?)</claim>", re.S)
_CHECK_A = re.compile(r"Claim A: <claim>(.*?)</claim>")
_ITEM_BY_A = {v[3]: k for k, v in ITEMS.items()}


def _set_file(tmp_path):
    pairs = [
        {
            "item": item,
            "stratum": stratum,
            "claim_a": {"id": f"x-{item}-a", "paper": P1, "type": "finding",
                        "section": "results", "text": a},
            "claim_b": {"id": f"x-{item}-b", "paper": P2, "type": "finding",
                        "section": "results", "text": b},
            "gold_relations": gold,
            "gold_direction": direction,
        }
        for item, (stratum, gold, direction, a, b) in ITEMS.items()
    ]
    path = tmp_path / "synthetic_set.json"
    path.write_text(json.dumps({"name": "synthetic", "sampling": SAMPLING, "pairs": pairs}))
    return path


def _fake_llm(body: dict) -> dict:
    system, user = (m["content"] for m in body["messages"])
    if system == _CONTRADICTION_CHECK_PROMPT:
        item = _ITEM_BY_A[_CHECK_A.search(user).group(1)]
        keep = item in CHECK_KEEPS
        return chat_response(json.dumps(
            {"scope_a": "x", "scope_b": "y", "same_scope": keep, "conflict": keep, "reason": "check"}
        ))
    rows = []
    for number, text_a in _PAIR.findall(user):
        item = _ITEM_BY_A[text_a]
        if item in ANSWERS:
            rows.append([int(number), *ANSWERS[item], f"reason {item}"])
    return chat_response(json.dumps({"r": rows}))


def test_stratum_weights_formula():
    assert score_dev.stratum_weights(SAMPLING) == {"SUPPORTS": 10.0, "CONTRADICTS": 2.0}
    weights = score_dev.stratum_weights(
        {"plan": {"X": 25, "Y": 5}, "stratum_totals": {"X": 3655, "Y": 23}}
    )
    assert weights == {"X": pytest.approx(146.2), "Y": pytest.approx(4.6)}


def test_weighted_precision_uses_stratum_weights():
    items = [
        {"item": "1", "stratum": "X", "gold_relations": ["SUPPORTS"]},
        {"item": "2", "stratum": "Y", "gold_relations": ["NONE"]},
    ]
    preds = {"1": score_dev.Prediction("SUPPORTS"), "2": score_dev.Prediction("SUPPORTS")}
    metrics = score_dev.score(items, preds, {"X": 3.0, "Y": 1.0})
    assert metrics["precision_kept"] == 0.5
    assert metrics["weighted_precision_kept"] == pytest.approx(0.75)


def test_score_dev_end_to_end_on_synthetic_set(tmp_path, capsys):
    agent = fake(ComparatorAgent)(responses=[_fake_llm])
    out_dir = tmp_path / "out"
    summary = asyncio.run(
        score_dev.run_edges(_set_file(tmp_path), agent, get_ledger(), out_dir)
    )
    m = summary["metrics"]
    assert (m["false_edges"], m["gold_none"]) == (2, 3)
    assert (m["real_relations_kept"], m["gold_real"]) == (2, 3)
    assert (m["real_kept_direction_correct"], m["real_kept_with_gold_direction"]) == (1, 1)
    assert m["kept"] == 4
    assert m["precision_kept"] == 0.5
    # Kept: S1 (w10, wrong), S3 (w10, right), S4 (w10, right), C1 (w2, wrong).
    assert m["weighted_precision_kept"] == pytest.approx(20 / 32)
    assert m["weighted_precision_label"] == "estimated precision on the baseline's accepted pairs"

    # One paper pair at 10 per call: 1 compare call plus 2 contradiction checks.
    assert summary["usage"]["calls"] == 3
    assert summary["usage"]["cost_usd"] > 0
    assert summary["comparator"]["contradiction_kept"] == 1
    assert summary["comparator"]["contradiction_dropped"] == 1

    with (out_dir / "dev_edges.csv").open(encoding="utf-8") as handle:
        rows = {r["item"]: r for r in csv.DictReader(handle)}
    assert list(next(iter(rows.values()))) == list(score_dev.CSV_FIELDS)
    assert rows["S4"]["prediction"] == "REFINES" and rows["S4"]["direction"] == "ba"
    assert rows["S4"]["gold"] == "EXTENDS|REFINES"
    assert rows["C2"]["prediction"] == "NONE" and rows["C2"]["direction"] == ""
    assert rows["S1"]["reason"] == "reason S1"
    assert json.loads((out_dir / "dev_edges_summary.json").read_text())["metrics"] == m
    assert "estimated precision on the baseline's accepted pairs: 0.625" in capsys.readouterr().out

    # Claim ids never reach the model.
    for request in agent.requests:
        assert "x-S" not in request["body"]["messages"][1]["content"]
        assert ":a" not in request["body"]["messages"][1]["content"]


def test_totals_split_calls_and_cache_hits():
    rows = [
        {"status": "ok", "prompt_tokens": 10, "completion_tokens": 2, "cost_usd": 0.5},
        {"status": "cache_hit", "prompt_tokens": 10, "completion_tokens": 2, "cost_usd": 0.0},
        {"status": "http_500", "cost_usd": None},
    ]
    t = dev_common.totals(rows)
    assert (t["calls"], t["cache_hits"], t["failed"], t["prompt_tokens"]) == (2, 1, 1, 10)
    assert t["cost_usd"] == 0.5 and t["unpriced_rows"] == 1
