"""Dev scoring harness on a 6-pair synthetic set with known answers (fake client)."""

import asyncio
import csv
import json
import re

import pytest

from scripts import dev_common, score_dev
from src.agents.comparator import _CONTRADICTION_CHECK_PROMPT, ComparatorAgent
from src.core.config import get_settings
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


def test_build_pairs_uses_a_given_paper_id_else_the_title_hash():
    claim = {"paper": "Untitled", "text": "Invented claim on widget folding."}
    items = [
        {"item": "R1", "claim_a": {**claim, "paper_id": "P2"}, "claim_b": dict(claim)},
        {"item": "R2", "claim_a": {**claim, "paper_id": "P3"}, "claim_b": dict(claim)},
    ]
    pairs, titles = score_dev.build_pairs(items)
    assert [(a.paper_id, b.paper_id) for a, b in pairs] == [
        ("P2", score_dev._paper_id("Untitled")), ("P3", score_dev._paper_id("Untitled"))
    ]
    assert titles["P2"] == titles["P3"] == "Untitled"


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


# Trace set: one invented item per stage outcome, all in one paper pair.
TRACE_ITEMS = {
    "T1": "Kappa gains 2 points with warmup.",  # kept
    "T2": "Kappa uses 8 heads.",  # omitted by the model
    "T3": "Kappa runs on one GPU.",  # labelled NONE
    "T4": "Kappa converges in 3 epochs.",  # bad direction
    "T5": "Kappa prefers small batches.",  # below the strength threshold
    "T6": "Kappa improves with loss Q.",  # contradiction check rejects
    "T7": "Kappa degrades with dropout.",  # contradiction check keeps
    "T8": "Kappa skips layer norm.",  # short NONE row
}
TRACE_ROWS = {
    "T1": ["SUPPORTS", "ab", 0.9],
    "T3": ["NONE", "ab", 0.0],
    "T4": ["SUPPORTS", "a_to_b", 0.9],
    "T5": ["EXTENDS", "ba", 0.1],
    "T6": ["CONTRADICTS", "ab", 0.8],
    "T7": ["CONTRADICTS", "ab", 0.8],
}
UNMATCHED = [[99, "SUPPORTS", "ab", 0.9, "no such pair"], ["junk"]]
UNMATCHED_NONE = [98, "NONE"]  # NONE with a bad pair number: not a rejected row


def _trace_set(tmp_path):
    pairs = [
        {
            "item": item,
            "stratum": "SUPPORTS",
            "claim_a": {"paper": P1, "text": text},
            "claim_b": {"paper": P2, "text": f"Lambda counterpart of: {text}"},
            "gold_relations": ["NONE"],
            "gold_direction": None,
        }
        for item, text in TRACE_ITEMS.items()
    ]
    path = tmp_path / "trace_set.json"
    path.write_text(json.dumps({"name": "trace", "sampling": SAMPLING, "pairs": pairs}))
    return path


def _trace_llm(body: dict) -> dict:
    system, user = (m["content"] for m in body["messages"])
    item_by_text = {text: item for item, text in TRACE_ITEMS.items()}
    if system == _CONTRADICTION_CHECK_PROMPT:
        keep = item_by_text[_CHECK_A.search(user).group(1)] == "T7"
        return chat_response(json.dumps(
            {"same_scope": True, "conflict": keep, "reason": "check reason"}
        ))
    rows = []
    for number, text_a in _PAIR.findall(user):
        item = item_by_text[text_a]
        if item == "T8":
            rows.append([int(number), " none "])
        elif item in TRACE_ROWS:
            rows.append([int(number), *TRACE_ROWS[item], f"reason {item}"])
            if item == "T1":
                rows.append([int(number), "REFINES", "ab", 0.7, "repeat"])
    return chat_response(json.dumps({"r": rows + UNMATCHED + [UNMATCHED_NONE]}))


def test_trace_records_the_stage_each_pair_is_dropped_at(tmp_path, capsys):
    agent = fake(ComparatorAgent)(responses=[_trace_llm])
    out_dir = tmp_path / "out"
    summary = asyncio.run(
        score_dev.run_edges(_trace_set(tmp_path), agent, get_ledger(), out_dir)
    )
    with (out_dir / "dev_edges.csv").open(encoding="utf-8") as handle:
        rows = {r["item"]: r for r in csv.DictReader(handle)}
    got = {k: (r["dropped_at"], r["raw_relation"], r["raw_direction"], r["raw_strength"])
           for k, r in rows.items()}
    assert got == {
        "T1": ("", "SUPPORTS", "ab", "0.9"),
        "T2": ("omitted", "", "", ""),
        "T3": ("model_none", "NONE", "ab", "0.0"),
        "T4": ("validation", "SUPPORTS", "a_to_b", "0.9"),
        "T5": ("strength_filter", "EXTENDS", "ba", "0.1"),
        "T6": ("contradiction_check", "CONTRADICTS", "ab", "0.8"),
        "T7": ("", "CONTRADICTS", "ab", "0.8"),
        "T8": ("model_none", " none ", "", ""),
    }
    assert rows["T4"]["drop_reason"] == "bad direction"
    assert rows["T5"]["drop_reason"] == "strength 0.1 < threshold 0.15"
    assert rows["T6"]["drop_reason"] == "same_scope=true conflict=false: check reason"
    assert rows["T7"]["prediction"] == "CONTRADICTS"

    drops = {"contradiction_check": 1, "kept": 2, "model_none": 2, "omitted": 1,
             "strength_filter": 1, "validation": 1}
    assert summary["dropped_at"] == drops
    out = capsys.readouterr().out
    assert ("dropped_at: contradiction_check 1  kept 2  model_none 2  omitted 1  "
            "strength_filter 1  validation 1") in out

    rejected = [json.loads(line) for line in
                (out_dir / "rejected_rows.jsonl").read_text().splitlines()]
    assert {"batch": 1, "row": UNMATCHED[0], "reason": "bad pair number"} in rejected
    assert {"batch": 1, "row": UNMATCHED[1], "reason": "other"} in rejected
    assert all(r["row"] != UNMATCHED_NONE for r in rejected)
    assert len(rejected) == 3
    repeat = [r for r in rejected if r["reason"] == "duplicate"]
    assert len(repeat) == 1 and repeat[0]["row"][1:] == ["REFINES", "ab", 0.7, "repeat"]

    trace = {json.loads(line)["item"]: json.loads(line) for line in
             (out_dir / "dev_edges_trace.jsonl").read_text().splitlines()}
    assert trace["T6"]["check"]["same_scope"] is True
    assert trace["T6"]["check"]["conflict"] is False
    assert trace["T5"]["strength"]["threshold"] == 0.15


def test_trace_leaves_request_bodies_unchanged(tmp_path):
    data = score_dev.load_set(_trace_set(tmp_path))
    pairs, titles = score_dev.build_pairs(data["pairs"])

    traced = fake(ComparatorAgent)(responses=[_trace_llm])
    asyncio.run(score_dev.predict(traced, data["pairs"], []))
    plain = fake(ComparatorAgent)(responses=[_trace_llm])

    async def untraced():
        return [e async for e in plain.compare_pairs(pairs, titles)]

    asyncio.run(untraced())
    dump = lambda agent: sorted(json.dumps(r["body"]) for r in agent.requests)  # noqa: E731
    assert dump(traced) == dump(plain)


# ---------------------------------------------------------------------------
# edges --kind-filter
# ---------------------------------------------------------------------------

_KIND_CLAIM = re.compile(r"Claim (\d+)\nPaper: <title>.*?</title>\nQuote: <quote>(.*?)</quote>")
# Invented kinds: S2's claim A is trivia, C1's claim B is background.
KINDS = {"Kappa uses 12 layers.": "trivia", "Loss Q helps Lambda on set S.": "background"}


def _kind_llm(body: dict) -> dict:
    rows = [[int(n), KINDS.get(text, "finding")]
            for n, text in _KIND_CLAIM.findall(body["messages"][1]["content"])]
    return chat_response(json.dumps({"k": rows}))


def test_kind_filter_scores_all_pairs_and_the_filtered_subset(tmp_path, capsys, monkeypatch):
    from src.agents.claim_classifier import ClaimClassifierAgent

    # The counts below are measured under the stricter filter.
    monkeypatch.setenv("RC_COMPARE_KINDS", "finding,design_choice")
    get_settings.cache_clear()

    plain = fake(ComparatorAgent)(responses=[_fake_llm])
    asyncio.run(score_dev.run_edges(_set_file(tmp_path), plain, get_ledger(), tmp_path / "a"))
    capsys.readouterr()

    agent = fake(ComparatorAgent)(responses=[_fake_llm])
    classifier = fake(ClaimClassifierAgent)(responses=[_kind_llm])
    summary = asyncio.run(score_dev.run_edges(
        _set_file(tmp_path), agent, get_ledger(), tmp_path / "b", classifier
    ))

    # The Comparator sees exactly the same requests as without the flag.
    dump = lambda a: sorted(json.dumps(r["body"]) for r in a.requests)  # noqa: E731
    assert dump(agent) == dump(plain)
    assert summary["metrics"]["pairs"] == 6
    k = summary["kind_filter"]
    assert k["distinct_claims"] == 12
    assert (k["pairs_removed"], k["removed_gold_none"]) == (2, 2)
    assert k["metrics"]["pairs"] == 4
    # S1 (false edge) and C2 (dropped by the check) remain among the gold NONE / real pairs.
    assert (k["metrics"]["false_edges"], k["metrics"]["gold_none"]) == (1, 1)
    out = capsys.readouterr().out
    assert "pairs removed by the kind filter: 2 of 6; gold NONE among them: 2" in out
    assert "metrics on the 4 pairs that pass the filter:" in out
    with (tmp_path / "b" / "dev_edges_kinds.csv").open(encoding="utf-8") as handle:
        rows = {r["item"]: r for r in csv.DictReader(handle)}
    assert rows["S2"]["kind_a"] == "trivia" and rows["S2"]["compared"] == "False"
    sent = classifier.requests[0]["body"]["messages"][1]["content"]
    assert "x-S1-a" not in sent
