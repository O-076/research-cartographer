"""Blinded sampling from an invented run export (no network)."""

import csv
import json

import pytest

from scripts import sample_eval
from src.eval import files
from src.eval.sampling import SampleError, band_edges, band_index, band_label, draw


def _claim(cid, paper, title):
    return {
        "id": cid, "paper_id": paper, "paper_title": title, "text": f"claim text {cid}",
        "kind": "finding", "quote": f"quote {cid}", "quote_verified": True,
        "section": "results", "section_model": "results", "section_source": "heading",
        "confidence": 0.9,
    }


def _edge(eid, etype, source, target):
    return {
        "id": eid, "type": etype, "source_claim_id": source, "target_claim_id": target,
        "source_text": f"claim text {source}", "target_text": f"claim text {target}",
        "source_paper_id": "PA", "target_paper_id": "PB",
        "source_paper_title": "Invented A", "target_paper_title": "",
        "strength": 0.8, "direction": "ab", "reason": "SECRET SYSTEM REASON",
        "check_reason": "", "cosine": 0.6,
    }


def _pair(a, b, outcome, cosine):
    return {
        "batch": 0, "outcome": outcome, "claim_a_id": a, "claim_b_id": b,
        "paper_a_id": "PA", "paper_b_id": "PB", "paper_a_title": "Invented A",
        "paper_b_title": "Invented B", "claim_a_text": f"claim text {a}",
        "claim_b_text": f"claim text {b}", "cosine": cosine, "strength": 0.3,
        "direction": "ab", "reason": "SECRET SYSTEM REASON", "detail": "",
    }


def _export(tmp_path, n_edges=12, cut=None, dropped=None, compared=None):
    claims = [_claim(f"a{i:02d}", "PA", "Invented A") for i in range(30)]
    claims += [_claim(f"b{i:02d}", "PB", "Invented B") for i in range(5)]
    types = ["supports", "extends", "refines"]
    edges = [
        _edge(f"e{i:03d}", types[i % 3] if i < 30 else "supports", f"a{i % 30:02d}", f"b{i % 5}")
        for i in range(n_edges)
    ]
    if compared is None:
        compared = [_pair(f"a{i:02d}", f"b{i % 5:02d}", "model_none", 0.40 + i * 0.01)
                    for i in range(30)]
        compared += [_pair("a00", "b01", "budget_skipped", 0.5),
                     _pair("a01", "b02", "batch_failed", 0.5),
                     _pair("a02", "b03", "dropped_by_check", 0.5),
                     _pair("a03", "b04", "supports", 0.9)]
    out = tmp_path / "export"
    out.mkdir(parents=True)
    files.write_csv(out / "claims.csv", files.CLAIM_COLUMNS, claims)
    files.write_csv(out / "edges.csv", files.EDGE_COLUMNS, edges)
    files.write_jsonl(out / "compared_pairs.jsonl", compared)
    files.write_jsonl(out / "candidates_cut.jsonl", cut if cut is not None else [
        {"claim_a_id": f"a{i:02d}", "claim_b_id": f"b{(i + 1) % 5:02d}", "paper_a_id": "PA",
         "paper_b_id": "PB", "cosine": 0.36, "reason": "top_k"} for i in range(5, 30)
    ] + [{"claim_a_id": "a00", "claim_b_id": "b00", "cosine": 0.4, "reason": "top_k"}])
    files.write_jsonl(out / "dropped_contradictions.jsonl", dropped if dropped is not None else [
        {"drop": "check", "claim_a_id": "a02", "claim_b_id": "b03",
         "claim_a_text": "claim text a02", "claim_b_text": "claim text b03",
         "paper_a_title": "Invented A", "paper_b_title": "Invented B",
         "comparator_direction": "ba", "comparator_strength": 0.7,
         "comparator_reason": "SECRET SYSTEM REASON"},
    ])
    (out / "manifest.json").write_text(json.dumps({"run_id": "20260101T000000Z-x"}))
    return out


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_same_seed_gives_identical_files_and_another_seed_differs(tmp_path):
    export = _export(tmp_path)
    sample_eval.run_sampling(export, tmp_path / "s1", 2026)
    sample_eval.run_sampling(export, tmp_path / "s2", 2026)
    sample_eval.run_sampling(export, tmp_path / "s3", 7)
    for name in files.SAMPLE_PREFIX:
        for written in (name, files.key_name(name)):
            assert (tmp_path / "s1" / written).read_bytes() == (tmp_path / "s2" / written).read_bytes()
    assert (tmp_path / "s1" / "key_claims_sample.csv").read_bytes() != (
        tmp_path / "s3" / "key_claims_sample.csv"
    ).read_bytes()


def test_claims_are_capped_at_20_per_paper(tmp_path):
    manifest = sample_eval.run_sampling(_export(tmp_path), tmp_path / "s")
    sizes = manifest["files"]["claims_sample.csv"]
    assert sizes["strata"] == {"PA": {"population": 30, "sample": 20},
                               "PB": {"population": 5, "sample": 5}}
    keys = _rows(tmp_path / "s" / "key_claims_sample.csv")
    assert [k["item"] for k in keys] == [f"C{i:02d}" for i in range(1, 26)]
    assert {(k["stratum"], k["stratum_population"]) for k in keys} == {("PA", "30"), ("PB", "5")}


def test_edges_all_up_to_100_then_25_per_type(tmp_path):
    manifest = sample_eval.run_sampling(_export(tmp_path, n_edges=12), tmp_path / "s")
    assert manifest["files"]["edges_sample.csv"]["sample"] == 12

    manifest = sample_eval.run_sampling(_export(tmp_path / "big", n_edges=120), tmp_path / "t")
    strata = manifest["files"]["edges_sample.csv"]["strata"]
    assert strata == {"extends": {"population": 10, "sample": 10},
                      "refines": {"population": 10, "sample": 10},
                      "supports": {"population": 100, "sample": 25}}


def test_blinded_files_hold_no_reason_or_strength(tmp_path):
    sample_eval.run_sampling(_export(tmp_path), tmp_path / "s")
    for name, columns in files.SAMPLE_COLUMNS.items():
        text = (tmp_path / "s" / name).read_text(encoding="utf-8")
        assert text.splitlines()[0] == ",".join(columns)
        assert "SECRET SYSTEM REASON" not in text
        assert "strength" not in text and "0.8" not in text


def test_keys_match_blinded_items_in_order(tmp_path):
    sample_eval.run_sampling(_export(tmp_path), tmp_path / "s")
    for name in files.SAMPLE_PREFIX:
        blinded = _rows(tmp_path / "s" / name)
        keys = _rows(tmp_path / "s" / files.key_name(name))
        assert [b["item"] for b in blinded] == [k["item"] for k in keys]
    edge = _rows(tmp_path / "s" / "edges_sample.csv")[0]
    key = _rows(tmp_path / "s" / "key_edges_sample.csv")[0]
    assert edge["claim_a"] == f"claim text {key['claim_a_id']}"
    assert edge["papers_a_to_b"] == "Invented A -> Untitled"
    assert edge["system_type"] == key["system_outcome"].upper()


def test_rejected_keeps_model_decided_outcomes_in_three_bands(tmp_path):
    manifest = sample_eval.run_sampling(_export(tmp_path), tmp_path / "s")
    # 30 model_none pairs with cosine 0.40 .. 0.69: equal width 0.0967 per band.
    assert manifest["rejected_bands"] == pytest.approx([0.40, 0.4967, 0.5933, 0.69], abs=1e-4)
    strata = manifest["files"]["rejected_sample.csv"]["strata"]
    assert [s["population"] for s in strata.values()] == [10, 10, 10]
    assert manifest["never_sampled"] == {"batch_failed": 1, "budget_skipped": 1}
    assert manifest["judged_in_dropped"] == {"dropped_by_check": 1}
    keys = _rows(tmp_path / "s" / "key_rejected_sample.csv")
    assert {k["system_outcome"] for k in keys} == {"model_none"}
    assert all(k["band"] == k["stratum"] for k in keys)


def test_band_rule_closes_the_top_band():
    edges = band_edges([0.3, 0.6, 0.9])
    assert edges == pytest.approx([0.3, 0.5, 0.7, 0.9])
    assert [band_index(v, edges) for v in (0.3, 0.4999, 0.5, 0.69, 0.71, 0.9)] == [0, 0, 1, 1, 2, 2]
    assert band_label(2, edges) == "b3 [0.7000, 0.9000]"
    assert band_label(0, edges) == "b1 [0.3000, 0.5000)"


def test_rejected_without_cosine_stops(tmp_path):
    export = _export(tmp_path, compared=[_pair("a00", "b00", "model_none", None)])
    with pytest.raises(SampleError, match="no cosine"):
        sample_eval.run_sampling(export, tmp_path / "s")


def test_cut_drops_sent_pairs_and_takes_30(tmp_path):
    manifest = sample_eval.run_sampling(_export(tmp_path), tmp_path / "s")
    # 26 cut lines, one of them (a00, b00) was also compared: 25 remain, all sampled.
    assert manifest["files"]["cut_sample.csv"]["strata"] == {"all": {"population": 25, "sample": 25}}
    many = [{"claim_a_id": f"a{i:02d}", "claim_b_id": f"b{j:02d}", "cosine": 0.36,
             "reason": "call_cap"} for i in range(10) for j in range(5)]
    manifest = sample_eval.run_sampling(_export(tmp_path / "m", cut=many, compared=[]),
                                        tmp_path / "t")
    assert manifest["files"]["cut_sample.csv"]["sample"] == 30


def test_cut_pair_with_unknown_claim_stops(tmp_path):
    cut = [{"claim_a_id": "zz", "claim_b_id": "b00", "cosine": 0.4, "reason": "top_k"}]
    with pytest.raises(SampleError, match="zz"):
        sample_eval.run_sampling(_export(tmp_path, cut=cut), tmp_path / "s")


def test_dropped_contradiction_puts_the_source_claim_first(tmp_path):
    sample_eval.run_sampling(_export(tmp_path), tmp_path / "s")
    row = _rows(tmp_path / "s" / "contradictions_dropped.csv")[0]
    key = _rows(tmp_path / "s" / "key_contradictions_dropped.csv")[0]
    assert (row["item"], row["claim_a"], row["papers"]) == (
        "D01", "claim text b03", "Invented B | Invented A"
    )
    assert (key["claim_a_id"], key["claim_b_id"], key["system_outcome"], key["cosine"]) == (
        "b03", "a02", "check", "0.5"
    )


def test_replay_sampling_reads_edges_in_the_replay_direction(tmp_path):
    replay = tmp_path / "replay_x.jsonl"
    rows = [_pair("a00", "b00", "extends", 0.6), _pair("a01", "b01", "model_none", 0.5)]
    rows[0]["direction"] = "ba"
    files.write_jsonl(replay, rows)
    manifest = sample_eval.run_replay_sampling(replay, tmp_path / "s")
    assert manifest["files"]["edges_sample.csv"]["sample"] == 1
    key = _rows(tmp_path / "s" / "key_edges_sample.csv")[0]
    assert (key["claim_a_id"], key["claim_b_id"], key["system_outcome"]) == ("b00", "a00", "extends")
    assert not (tmp_path / "s" / "claims_sample.csv").exists()


def test_draw_samples_each_stratum_from_sorted_rows():
    strata = {"x": [{"id": i} for i in range(10)], "y": [{"id": 1}]}
    first = draw(strata, 3, 2026, lambda r: r["id"])
    again = draw({"y": strata["y"], "x": list(reversed(strata["x"]))}, 3, 2026, lambda r: r["id"])
    assert first == again
    assert sorted((d.stratum, d.sample, d.population) for d in first)[0] == ("x", 3, 10)


def test_item_ids_widen_from_100_items():
    assert files.item_ids("C", 3) == ["C01", "C02", "C03"]
    assert files.item_ids("E", 100)[0] == "E001"
