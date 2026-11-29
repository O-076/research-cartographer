"""Scoring judged samples from invented keys and label files (no network)."""

import json

import pytest

from scripts import score_eval
from src.eval import files
from src.eval.labels import LabelError, load_labels
from src.eval.stats import Stratum, estimated_count, share, shifted, stratified_share

LABEL_COLUMNS = ("item", "label", "should_be", "confidence", "note", "quote_supports")


def _pair_key(item, stratum, population, a="a", b="b", outcome="supports"):
    return {"item": item, "edge_id": "", "claim_a_id": f"{a}{item}", "claim_b_id": f"{b}{item}",
            "system_outcome": outcome, "strength": "0.8", "cosine": "0.5", "band": "",
            "stratum": stratum, "stratum_population": population, "stratum_sample": ""}


def _claim_key(item, paper, population, kind="finding", verified="true"):
    return {"item": item, "claim_id": f"c{item}", "paper_id": paper, "paper": f"Invented {paper}",
            "system_outcome": kind, "quote_verified": verified, "section": "results",
            "stratum": paper, "stratum_population": population, "stratum_sample": ""}


# Final labels: item -> (label, should_be, quote_supports)
EDGES = {"E01": ("supports", "Correct"), "E02": ("supports", "Correct"),
         "E03": ("supports", "Correct"), "E04": ("supports", "Wrong type"),
         "E05": ("extends", "Correct"), "E06": ("extends", "Unsure")}
REJECTED = {"R01": ("b1", "Missed"), "R02": ("b1", "No relation"),
            "R03": ("b2", "No relation"), "R04": ("b2", "No relation")}
CUT = {"K01": "No relation", "K02": "No relation"}
DROPPED = {"D01": "Correct", "D02": "Wrong direction", "D03": "Should be none"}
CLAIMS = {"C01": ("PA", "Finding", "yes"), "C02": ("PA", "Trivia", "no"),
          "C03": ("PB", "Design choice", "yes"), "C04": ("PB", "Finding", "yes")}
POPULATIONS = {"supports": "100", "extends": "10", "b1": "50", "b2": "10", "PA": "30", "PB": "4"}


def _keys(folder, edges_only=False):
    folder.mkdir(parents=True, exist_ok=True)
    edge_rows = [_pair_key(i, t, POPULATIONS[t], outcome=t) for i, (t, _) in EDGES.items()]
    files.write_csv(folder / "key_edges_sample.csv", files.PAIR_KEY_COLUMNS, edge_rows)
    if edges_only:
        return
    files.write_csv(folder / "key_rejected_sample.csv", files.PAIR_KEY_COLUMNS,
                    [_pair_key(i, s, POPULATIONS[s], outcome="model_none")
                     for i, (s, _) in REJECTED.items()])
    files.write_csv(folder / "key_cut_sample.csv", files.PAIR_KEY_COLUMNS,
                    [_pair_key(i, "all", "40", outcome="top_k") for i in CUT])
    files.write_csv(folder / "key_contradictions_dropped.csv", files.PAIR_KEY_COLUMNS,
                    [_pair_key(i, "all", "3", outcome="check") for i in DROPPED])
    files.write_csv(folder / "key_claims_sample.csv", files.CLAIM_KEY_COLUMNS,
                    [_claim_key(i, p, POPULATIONS[p]) for i, (p, _, _) in CLAIMS.items()])
    (folder / "sample_manifest.json").write_text(json.dumps({
        "run_id": "20260101T000000Z-x", "seed": 2026,
        "never_sampled": {"batch_failed": 2, "budget_skipped": 5},
    }))


def _final_rows(edges_only=False):
    rows = [{"item": i, "label": label} for i, (_, label) in EDGES.items()]
    if edges_only:
        return rows
    rows += [{"item": i, "label": label, "should_be": "SUPPORTS" if label == "Missed" else ""}
             for i, (_, label) in REJECTED.items()]
    rows += [{"item": i, "label": label} for i, label in CUT.items()]
    rows += [{"item": i, "label": label} for i, label in DROPPED.items()]
    rows += [{"item": i, "label": label, "quote_supports": quote}
             for i, (_, label, quote) in CLAIMS.items()]
    return rows


def _labels(folder, sonnet, opus, adjudicated=None):
    folder.mkdir(parents=True, exist_ok=True)
    files.write_csv(folder / "labels_sonnet.csv", LABEL_COLUMNS, sonnet)
    files.write_csv(folder / "labels_opus.csv", LABEL_COLUMNS, opus)
    if adjudicated is not None:
        files.write_csv(folder / "adjudicated.csv", LABEL_COLUMNS, adjudicated)


def _with(rows, item, **changes):
    return [{**r, **changes} if r["item"] == item else dict(r) for r in rows]


def test_final_label_is_the_agreed_or_the_adjudicated_one(tmp_path):
    rows = _final_rows()
    opus = _with(rows, "E04", label="wrong DIRECTION")
    _labels(tmp_path, rows, opus, [{"item": "E04", "label": "Should be none"}])
    labels = load_labels(tmp_path, [r["item"] for r in rows])
    assert labels.final["E01"].label == "Correct"
    assert labels.final["E04"].label == "Should be none"
    assert labels.judges["labels_opus.csv"]["E04"].label == "Wrong direction"
    assert labels.final["R01"].should_be == "SUPPORTS"
    assert labels.final["C02"].quote_supports == "no"


def test_disagreement_without_adjudication_stops(tmp_path):
    rows = _final_rows()
    _labels(tmp_path, rows, _with(rows, "C01", quote_supports="no"))
    with pytest.raises(LabelError) as exc:
        load_labels(tmp_path, [r["item"] for r in rows])
    assert exc.value.problems == [
        "C01: judges disagree (Finding / Finding, quote_supports yes / no) "
        "and adjudicated.csv has no row"
    ]


def test_every_label_problem_is_listed_before_scoring(tmp_path):
    keys, labels_dir = tmp_path / "keys", tmp_path / "labels"
    _keys(keys)
    rows = _final_rows()
    sonnet = [r for r in rows if r["item"] != "E02"] + [{"item": "E99", "label": "Correct"}]
    sonnet = _with(sonnet, "E01", label="Corect")
    opus = _with(_with(rows, "R01", should_be="SIDEWAYS"), "C03", quote_supports="maybe")
    _labels(labels_dir, sonnet, opus)
    with pytest.raises(score_eval.ScoreError) as exc:
        score_eval.score(keys, labels_dir)
    problems = exc.value.problems
    assert any("labels_sonnet.csv: E01 label 'Corect' is not one of" in p for p in problems)
    assert any("labels_sonnet.csv: E99 is not an item of the key files" in p for p in problems)
    assert any("labels_sonnet.csv: E02 has no label" in p for p in problems)
    assert any("labels_opus.csv: R01 is Missed but should_be 'SIDEWAYS'" in p for p in problems)
    assert any("labels_opus.csv: C03 quote_supports 'maybe' is not yes or no" in p for p in problems)
    assert not (tmp_path / "out.md").exists()


def test_missing_judge_file_stops(tmp_path):
    keys = tmp_path / "keys"
    _keys(keys, edges_only=True)
    (tmp_path / "labels").mkdir()
    files.write_csv(tmp_path / "labels" / "labels_sonnet.csv", LABEL_COLUMNS,
                    _final_rows(edges_only=True))
    with pytest.raises(score_eval.ScoreError) as exc:
        score_eval.score(keys, tmp_path / "labels")
    assert any("labels_opus.csv: file not found" in p for p in exc.value.problems)


def test_report_numbers(tmp_path):
    keys, labels_dir = tmp_path / "keys", tmp_path / "labels"
    _keys(keys)
    rows = _final_rows()
    _labels(labels_dir, rows, rows)
    report = score_eval.score(keys, labels_dir)

    precision = stratified_share([Stratum("extends", 1, 1, 10), Stratum("supports", 3, 4, 100)])
    assert precision.value == pytest.approx((10 * 1.0 + 100 * 0.75) / 110)
    assert f"| all types, weighted | 110 | 5 | 4 | {score_eval.fmt_share(precision)} |" in report
    assert f"| supports | 100 | 4 | 3 | {score_eval.fmt_share(share(3, 4))} |" in report
    related = stratified_share([Stratum("extends", 1, 1, 10), Stratum("supports", 4, 4, 100)])
    assert f"| all types, weighted | 110 | 5 | 5 | {score_eval.fmt_share(related)} |" in report
    assert "| supports | 100 | 4 | 3 | 1 | 0 | 0 | 0 |" in report

    missed = estimated_count([Stratum("b1", 1, 2, 50), Stratum("b2", 0, 2, 10)])
    assert missed.value == pytest.approx(25.0)
    assert f"Estimated missed relations among all 60 pairs: {score_eval.fmt_count(missed)}" in report
    assert "Real contradictions (Correct or Wrong direction): 2 of 3 dropped" in report
    assert f"| Total | {score_eval.fmt_count(shifted(missed, 2))} |" in report
    assert "Never sampled and not in the total: batch_failed 2 and budget_skipped 5" in report
    assert "| SUPPORTS | 1 |" in report

    assert "| Invented PA | 30 | 2 | 1 | 0 | 1 | 0 | 0 |" in report
    assert f"| Invented PA | 2 | 1 | {score_eval.fmt_share(share(1, 2))} |" in report
    assert score_eval.FPC_NOTE in report
    assert "| cut_sample.csv | label | 2 | 1.000 | undefined (one label only) |" in report
    assert "| edges_sample.csv | label | 6 | 1.000 | 1.000 |" in report
    assert "| edges_sample.csv | Correct or not | 6 | 1.000 | 1.000 |" in report


def test_edges_only_keys_folder_scores_on_its_own(tmp_path):
    keys, labels_dir = tmp_path / "keys", tmp_path / "labels"
    _keys(keys, edges_only=True)
    rows = _final_rows(edges_only=True)
    _labels(labels_dir, rows, _with(rows, "E04", label="Correct"),
            [{"item": "E04", "label": "Wrong type"}])
    report = score_eval.score(keys, labels_dir)
    assert "## Edges (E)" in report
    assert "## Claims (C)" not in report and "Missed relations, total" not in report
    assert "Source: not recorded" in report
    assert "| edges_sample.csv | label | 6 | 0.833 |" in report


def _replay_folder(tmp_path):
    replay = tmp_path / "replay_nano.jsonl"
    files.write_jsonl(replay, [
        {"outcome": "supports", "direction": "ab", "claim_a_id": "x1", "claim_b_id": "y1",
         "claim_a_text": "t", "claim_b_text": "t", "paper_a_title": "A", "paper_b_title": "B"},
        {"outcome": "extends", "direction": "ba", "claim_a_id": "x2", "claim_b_id": "y2",
         "claim_a_text": "t", "claim_b_text": "t", "paper_a_title": "A", "paper_b_title": "B"},
        {"outcome": "model_none", "direction": None, "claim_a_id": "x3", "claim_b_id": "y3"},
    ])
    folder = tmp_path / "replay_sample"
    folder.mkdir()
    rows = [{**_pair_key("E01", "supports", "1", outcome="supports"),
             "claim_a_id": "x1", "claim_b_id": "y1"},
            {**_pair_key("E02", "extends", "1", outcome="extends"),
             "claim_a_id": "y2", "claim_b_id": "x2"}]
    files.write_csv(folder / "key_edges_sample.csv", files.PAIR_KEY_COLUMNS, rows)
    labels = [{"item": "E01", "label": "Correct"}, {"item": "E02", "label": "Wrong type"}]
    _labels(folder, labels, labels)
    return replay, folder


def test_replay_edges_get_the_same_tables(tmp_path):
    keys, labels_dir = tmp_path / "keys", tmp_path / "labels"
    _keys(keys, edges_only=True)
    rows = _final_rows(edges_only=True)
    _labels(labels_dir, rows, rows)
    replay, folder = _replay_folder(tmp_path)
    report = score_eval.score(keys, labels_dir, replay, folder)
    assert "## Replay replay_nano: edges" in report
    assert f"| supports | 1 | 1 | 1 | {score_eval.fmt_share(share(1, 1))} |" in report
    assert "## Replay replay_nano: judge agreement" in report


def test_replay_key_must_match_a_replay_edge(tmp_path):
    keys, labels_dir = tmp_path / "keys", tmp_path / "labels"
    _keys(keys, edges_only=True)
    _labels(labels_dir, _final_rows(edges_only=True), _final_rows(edges_only=True))
    replay, folder = _replay_folder(tmp_path)
    rows = files.read_csv(folder / "key_edges_sample.csv")
    rows[1]["claim_a_id"], rows[1]["claim_b_id"] = "x2", "y2"  # the replay edge points y2 -> x2
    files.write_csv(folder / "key_edges_sample.csv", files.PAIR_KEY_COLUMNS, rows)
    with pytest.raises(score_eval.ScoreError) as exc:
        score_eval.score(keys, labels_dir, replay, folder)
    assert exc.value.problems == ["replay key E02: no extends edge x2 -> y2 in the replay file"]


def test_key_strata_need_one_population(tmp_path):
    keys = tmp_path / "keys"
    _keys(keys, edges_only=True)
    rows = files.read_csv(keys / "key_edges_sample.csv")
    rows[0]["stratum_population"] = "99"
    files.write_csv(keys / "key_edges_sample.csv", files.PAIR_KEY_COLUMNS, rows)
    problems = score_eval.check_keys(score_eval.load_keys(keys), "keys")
    assert problems == ["key_edges_sample.csv: stratum supports has two population sizes"]
