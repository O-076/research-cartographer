"""Run export from an invented graph snapshot and invented run files (no Neo4j, no network)."""

import csv
import json

from scripts import export_run
from src.eval import files
from src.eval.export import build_export, run_paper_ids

PRICES = {"m-test": {"input": 1.0, "cached_input": 0.5, "output": 2.0}}


def _claim(cid, paper, kind="finding", section="results", verified=True):
    return {
        "label": "Claim", "id": cid, "paper_id": paper, "text": f"text {cid}", "kind": kind,
        "quote": f"quote {cid}", "quote_verified": verified, "section": section,
        "section_model": "results", "section_source": "heading", "confidence": 0.9,
        "type": "finding", "created_at": "2026-01-01T00:00:00+00:00",
    }


def _rel(source, target, rel_type, **props):
    return {"id": props.pop("id", f"{source}-{target}"), "source": source, "target": target,
            "rel_type": rel_type, **props}


def _graph():
    nodes = [
        {"label": "Paper", "id": "P1", "title": "Invented paper Alpha", "year": 2024,
         "status": "complete"},
        {"label": "Paper", "id": "P2", "title": "Invented paper Beta", "year": 2025,
         "status": "complete"},
        {"label": "Paper", "id": "P9", "title": "Invented paper outside", "status": "complete"},
        _claim("c1", "P1"),
        _claim("c2", "P1", kind="design_choice", section="methods", verified=False),
        _claim("c3", "P2"),
        _claim("c4", "P2", kind="trivia", section="intro"),
        _claim("c9", "P9"),
        {"label": "Concept", "id": "k1", "name": "warmup"},
        {"label": "Concept", "id": "k2", "name": "pruning"},
        {"label": "OpenQuestion", "id": "q1", "question": "Does warmup help?",
         "novelty_score": 0.8, "novelty_basis": "openalex", "status": "open",
         "related_claim_ids": ["c1", "c3"]},
        {"label": "OpenQuestion", "id": "q2", "question": "Outside question",
         "novelty_score": 0.5, "novelty_basis": "deterministic", "status": "open",
         "related_claim_ids": ["c9"]},
    ]
    semantic = dict(strength=0.8, reasoning="r", check_reason="")
    edges = [
        _rel("P1", "c1", "CONTAINS"),
        _rel("c1", "c3", "SUPPORTS", id="e1", type="supports", **semantic),
        _rel("c4", "c2", "EXTENDS", id="e2", type="extends", **semantic),
        _rel("c2", "c3", "REFINES", id="e3", type="refines", **semantic),
        _rel("c1", "c9", "CONTRADICTS", id="e9", type="contradicts", **semantic),
        _rel("c1", "k1", "RELATES_TO"),
        _rel("c3", "k1", "RELATES_TO"),
        _rel("c9", "k2", "RELATES_TO"),
    ]
    return {"nodes": nodes, "edges": edges}


COMPARED = [
    {"batch": 0, "outcome": "supports", "claim_a_id": "c1", "claim_b_id": "c3",
     "paper_a_id": "P1", "paper_b_id": "P2", "cosine": 0.71},
    {"batch": 0, "outcome": "extends", "claim_a_id": "c2", "claim_b_id": "c4",
     "paper_a_id": "P1", "paper_b_id": "P2", "cosine": 0.55},
    {"batch": 1, "outcome": "model_none", "claim_a_id": "c2", "claim_b_id": "c3",
     "paper_a_id": "P1", "paper_b_id": "P2", "cosine": 0.40},
    {"batch": 1, "outcome": "budget_skipped", "claim_a_id": "c1", "claim_b_id": "c4",
     "paper_a_id": "P1", "paper_b_id": "P2", "cosine": 0.39},
]
CUT = [{"claim_a_id": "c2", "claim_b_id": "c3", "paper_a_id": "P1", "paper_b_id": "P2",
        "cosine": 0.36, "reason": "top_k"}]
USAGE = [
    {"agent": "extractor", "purpose": "extract_claims", "model": "m-test", "paper_id": "P1",
     "prompt_tokens": 1000, "cached_tokens": 200, "completion_tokens": 100, "status": "ok"},
    {"agent": "extractor", "purpose": "extract_claims", "model": "m-test", "paper_id": "P2",
     "prompt_tokens": 1000, "cached_tokens": 0, "completion_tokens": 0, "status": "cache_hit"},
    {"agent": "comparator", "purpose": "compare_pairs", "model": "m-other", "paper_id": "P1",
     "prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 5, "status": "ok"},
]


def _run_dir(tmp_path):
    run = tmp_path / "runs" / "20260101T000000Z-test"
    run.mkdir(parents=True)
    files.write_jsonl(run / "compared_pairs.jsonl", COMPARED)
    files.write_jsonl(run / "candidates_cut.jsonl", CUT)
    files.write_jsonl(run / "usage.jsonl", USAGE)
    (run / "manifest.json").write_text(json.dumps({"run_id": "20260101T000000Z-test"}))
    return run


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_run_paper_ids_collects_every_paper_field():
    assert run_paper_ids(USAGE, COMPARED, CUT) == {"P1", "P2"}


def test_scope_keeps_run_papers_and_counts_what_is_left_out():
    export = build_export(_graph(), COMPARED, {"P1", "P2"})
    assert [p["paper_id"] for p in export.papers] == ["P1", "P2"]
    assert [c["id"] for c in export.claims] == ["c1", "c2", "c3", "c4"]
    assert [e["id"] for e in export.edges] == ["e2", "e3", "e1"]
    assert [c["id"] for c in export.concepts] == ["k1"]
    assert [q["id"] for q in export.questions] == ["q1"]
    assert export.left_out == {"papers": 1, "claims": 1, "edges": 1, "concepts": 1, "questions": 1}


def test_edge_direction_and_cosine_come_from_the_compared_pair():
    edges = {e["id"]: e for e in build_export(_graph(), COMPARED, {"P1", "P2"}).edges}
    assert (edges["e1"]["direction"], edges["e1"]["cosine"]) == ("ab", 0.71)
    assert (edges["e2"]["direction"], edges["e2"]["cosine"]) == ("ba", 0.55)
    assert (edges["e3"]["direction"], edges["e3"]["cosine"]) == ("ab", 0.40)
    assert edges["e2"]["source_text"] == "text c4"
    assert edges["e2"]["target_paper_title"] == "Invented paper Alpha"


def test_edge_without_pair_and_outcome_mismatch_are_counted():
    export = build_export(_graph(), COMPARED, {"P1", "P2"})
    # e3 (c2, c3) is in the graph, but its compared pair was logged as model_none.
    assert export.edges_without_pair == 0
    assert export.edges_outcome_differs == 1
    export = build_export(_graph(), COMPARED[:2], {"P1", "P2"})
    assert export.edges_without_pair == 1
    e3 = next(e for e in export.edges if e["id"] == "e3")
    assert (e3["direction"], e3["cosine"]) == ("", None)


def test_concept_usage_counts_claims_and_papers():
    export = build_export(_graph(), COMPARED, None)
    concepts = {c["id"]: c for c in export.concepts}
    assert (concepts["k1"]["claims"], concepts["k1"]["papers"]) == (2, 2)
    assert (concepts["k2"]["claims"], concepts["k2"]["papers"]) == (1, 1)
    assert export.left_out == {"papers": 0, "claims": 0, "edges": 0, "concepts": 0, "questions": 0}


def test_write_export_writes_csvs_copies_files_and_summary(tmp_path):
    run = _run_dir(tmp_path)
    out = tmp_path / "export"
    export_run.write_export(run, out, _graph(), prices=PRICES)

    claims = _rows(out / "claims.csv")
    assert list(claims[0]) == list(files.CLAIM_COLUMNS)
    assert claims[1]["quote_verified"] == "false"
    assert claims[1]["paper_title"] == "Invented paper Alpha"
    questions = _rows(out / "questions.csv")
    assert questions[0]["related_claim_ids"] == "c1;c3"
    for name in ("compared_pairs.jsonl", "candidates_cut.jsonl", "usage.jsonl", "manifest.json"):
        assert (out / name).read_bytes() == (run / name).read_bytes()
    assert not (out / "dropped_contradictions.jsonl").exists()

    summary = (out / "summary.txt").read_text(encoding="utf-8")
    assert "Run: 20260101T000000Z-test" in summary
    assert "Missing run files: dropped_contradictions.jsonl" in summary
    assert "Never sampled by sample_eval.py: batch_failed 0, budget_skipped 1" in summary
    assert "design_choice  1" in summary
    assert "top_k   1" in summary


def test_cost_lines_price_rows_per_agent_purpose_and_model():
    lines = export_run.cost_lines(USAGE, PRICES)
    text = "\n".join(lines)
    # (1000 - 200) * 1.0 + 200 * 0.5 + 100 * 2.0 = 1100 tokens-USD per 1M -> 0.0011
    row = next(line for line in lines if line.startswith("extractor"))
    assert row.split()[3:5] == ["1", "1"]  # calls, hits
    assert "0.0011" in row
    # the cache hit would have cost 1000 * 1.0 / 1M = 0.0010 (saved_usd)
    assert row.split()[-1] == "0.0010"
    assert "No price in config/prices.json, cost not included: m-other (1 rows)" in text
