"""Dev set key files from an invented dev set (no eval/dev content, no network)."""

import csv
import json

import pytest

from scripts import dev_keys, score_eval
from src.eval import files
from src.eval.stats import Stratum, stratified_share

LABEL_COLUMNS = ("item", "label", "should_be", "confidence", "note")


def _pair(item, stratum, a_text, b_text, strength=0.8):
    return {
        "item": item, "stratum": stratum, "baseline_type": stratum, "baseline_strength": strength,
        "claim_a": {"id": f"x-{item}-a", "paper": "Invented study Kappa", "section": "results",
                    "text": a_text, "type": "finding"},
        "claim_b": {"id": f"x-{item}-b", "paper": "Invented study Lambda", "section": "results",
                    "text": b_text, "type": "finding"},
        "gold_relations": ["NONE"], "gold_direction": None,
    }


def _set(tmp_path, pairs=None, plan=None):
    data = {
        "name": "invented",
        "sampling": {"seed": 7, "plan": plan or {"SUPPORTS": 2, "EXTENDS": 2},
                     "stratum_totals": {"SUPPORTS": 40, "EXTENDS": 9}},
        "pairs": pairs or [
            _pair("E01", "SUPPORTS", "Warmup helps widget folding.", "Warmup helps folding."),
            _pair("E02", "EXTENDS", "Folding works at 1B.", "Folding works above 1B."),
            _pair("E03", "SUPPORTS", "Widgets fold faster.", "Folding is faster."),
            _pair("E04", "EXTENDS", "Loss Q helps folding.", "Loss Q helps on set S."),
        ],
    }
    path = tmp_path / "invented_set.json"
    path.write_text(json.dumps(data))
    return path


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_writes_blinded_edges_and_keys_with_set_strata(tmp_path):
    manifest, warnings = dev_keys.write_dev_keys(_set(tmp_path), tmp_path / "out")
    blinded = _rows(tmp_path / "out" / "edges_sample.csv")
    keys = _rows(tmp_path / "out" / "key_edges_sample.csv")
    assert list(blinded[0]) == list(files.EDGE_SAMPLE_COLUMNS)
    assert [b["item"] for b in blinded] == ["E01", "E02", "E03", "E04"]
    assert blinded[1] == {
        "item": "E02", "system_type": "EXTENDS", "claim_a": "Folding works at 1B.",
        "claim_b": "Folding works above 1B.",
        "papers_a_to_b": "Invented study Kappa -> Invented study Lambda",
    }
    assert (keys[0]["stratum"], keys[0]["stratum_population"], keys[0]["stratum_sample"]) == (
        "supports", "40", "2"
    )
    assert (keys[1]["claim_a_id"], keys[1]["system_outcome"], keys[1]["strength"]) == (
        "x-E02-a", "extends", "0.8"
    )
    assert manifest["files"]["edges_sample.csv"]["population"] == 49
    assert warnings == []


def test_count_that_differs_from_the_plan_is_a_warning(tmp_path):
    _, warnings = dev_keys.write_dev_keys(
        _set(tmp_path, plan={"SUPPORTS": 2, "EXTENDS": 3}), tmp_path / "out"
    )
    assert warnings == ["stratum EXTENDS: 2 items, sampling.plan says 3"]


def test_bad_items_and_strata_stop_with_a_list(tmp_path):
    pairs = [_pair("E01", "SUPPORTS", "a", "b"), _pair("X02", "SUPPORTS", "a", "b"),
             {**_pair("E03", "SUPPORTS", "a", "b"), "baseline_type": "EXTENDS"},
             _pair("E04", "REFINES", "a", "b")]
    with pytest.raises(dev_keys.DevKeysError) as exc:
        dev_keys.write_dev_keys(_set(tmp_path, pairs=pairs), tmp_path / "out")
    assert exc.value.problems == [
        "X02: item does not start with E",
        "E03: stratum 'SUPPORTS' differs from baseline_type 'EXTENDS'",
        "E04: stratum 'REFINES' needs whole numbers in plan and stratum_totals",
    ]
    assert not (tmp_path / "out").exists()


def test_score_eval_scores_the_dev_keys(tmp_path):
    dev_keys.write_dev_keys(_set(tmp_path), tmp_path / "out")
    labels = [{"item": "E01", "label": "Correct"}, {"item": "E02", "label": "Correct"},
              {"item": "E03", "label": "Should be none"}, {"item": "E04", "label": "Wrong type"}]
    for name in ("labels_sonnet.csv", "labels_opus.csv"):
        files.write_csv(tmp_path / "out" / name, LABEL_COLUMNS, labels)
    report = score_eval.score(tmp_path / "out", tmp_path / "out")
    # weights 40/49 and 9/49 as score_dev.stratum_weights would give (40/2, 9/2, normalized)
    weighted = stratified_share([Stratum("extends", 1, 2, 9), Stratum("supports", 1, 2, 40)])
    assert weighted.value == pytest.approx(0.5)
    assert f"| all types, weighted | 49 | 4 | 2 | {score_eval.fmt_share(weighted)} |" in report
    assert "Source: " + str(tmp_path / "invented_set.json") in report


def test_out_dir_must_be_ignored_or_outside_the_repo(tmp_path):
    assert dev_keys.out_dir_allowed(tmp_path / "anywhere")
    assert dev_keys.out_dir_allowed(dev_keys.PROJECT_ROOT / "runs" / "dev-keys")
    assert dev_keys.out_dir_allowed(dev_keys.PROJECT_ROOT / "scratch" / "dev-keys")
    assert not dev_keys.out_dir_allowed(dev_keys.PROJECT_ROOT / "docs" / "dev-keys")
