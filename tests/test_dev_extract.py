"""dev_extract: parser plus Extractor, and the --project plan, with a fake client."""

import asyncio
import json
import os
import re

from scripts import dev_common, dev_extract
from src.agents.claim_classifier import ClaimClassifierAgent
from src.agents.comparator import ComparatorAgent
from src.agents.extractor import ExtractorAgent
from src.graph.concept_merge import concept_id
from src.graph.schema import Claim, Concept
from src.ingestion.pdf_parser import PaperChunk, ParsedPaper
from tests.fakes import chat_response, fake

TEXT = "The invented model Sigma doubles throughput on benchmark Omega."


def test_extract_paper_and_summary(tmp_path, monkeypatch):
    pdf = tmp_path / "invented.pdf"
    pdf.write_bytes(b"%PDF-fake")

    async def fake_parse(pdf_bytes, paper_id):
        return ParsedPaper([PaperChunk(paper_id, 0, TEXT, "results", 9, [1])])

    monkeypatch.setattr(dev_extract, "parse_pdf_document", fake_parse)
    claim = {"text": "Sigma doubles throughput on Omega.", "type": "finding",
             "confidence": 0.9, "section": "results", "concepts": [],
             "quote": "doubles throughput on benchmark Omega"}
    agent = fake(ExtractorAgent)(responses=[chat_response(json.dumps({"claims": [claim]}))])

    paper_id, chunk_count, claims, stats, section_map = asyncio.run(
        dev_extract.extract_paper(agent, pdf)
    )
    assert section_map is None

    assert paper_id == dev_extract.paper_id_for(b"%PDF-fake") and paper_id.startswith("pdf-")
    assert chunk_count == 1 and claims[0].quote_verified
    row = dev_extract.claim_row(pdf, claims[0])
    assert row["pdf"] == "invented.pdf" and row["quote_verified"] is True
    summary = dev_extract.paper_summary(pdf, chunk_count, claims, {
        "calls": 2, "cache_hits": 0, "failed": 0, "prompt_tokens": 1, "cached_tokens": 0,
        "completion_tokens": 1, "reasoning_tokens": 0, "cost_usd": 0.001, "unpriced_rows": 0,
    }, {**stats, "retries": 1, "splits": 1}, section_map)
    assert "chunks 1  claims 1  verified quotes 1 (100.0%)" in summary
    assert "headings: none detected" in summary
    assert "per section (derived / model): results 1 / 1" in summary
    assert "section source: model 1" in summary
    assert row["section_source"] == "model" and row["section_model"] == "results"
    assert stats == {"truncated": 0, "retries": 0, "splits": 0, "halves_skipped": 0}
    assert "truncation: retries 1  splits 1  halves skipped 0" in summary


# ---------------------------------------------------------------------------
# --project: kinds, concept merges, candidate selection and projected cost
# ---------------------------------------------------------------------------

_KIND_CLAIM = re.compile(r"Claim (\d+)\nPaper: <title>.*?</title>\nQuote: <quote>(.*?)</quote>")


def _c(name, vector):
    return Concept(id=concept_id(name), name=name, embedding=vector)


def _papers():
    p1 = [
        (Claim(id="c1", paper_id="p1", text="Upsilon wins on set K.", embedding=[1.0, 0.0]),
         [_c("Routers", [0.0, 1.0, 0.0]), _c("Sparse Routing", [1.0, 0.0, 0.0])]),
        (Claim(id="c2", paper_id="p1", text="Upsilon trains 5 epochs.", embedding=[0.0, 1.0]),
         [_c("router", [0.0, 1.0, 0.0]), _c("Token Routing", [0.96, 0.28, 0.0]),
          _c("Pruning", [0.0, 0.0, 1.0]), _c("Quantization", [0.0, 0.43589, 0.9])]),
    ]
    p2 = [
        (Claim(id="d1", paper_id="p2", text="Phi wins on set K.", embedding=[1.0, 0.0]),
         [_c("Router", [0.0, 1.0, 0.0])]),
        (Claim(id="d2", paper_id="p2", text="Phi nearly wins on K.", embedding=[0.9, 0.43589]),
         []),
    ]
    return [("one.pdf", "p1", p1), ("two.pdf", "p2", p2)]


def _kinds(body):
    kinds = {"Upsilon trains 5 epochs.": "trivia"}
    rows = [[int(n), kinds.get(t, "finding")]
            for n, t in _KIND_CLAIM.findall(body["messages"][1]["content"])]
    return chat_response(json.dumps({"k": rows}))


def test_project_plans_calls_kinds_and_concept_merges():
    classifier = fake(ClaimClassifierAgent)(responses=[_kinds])
    comparator = fake(ComparatorAgent)()
    planned = asyncio.run(dev_extract.project_papers(_papers(), classifier, comparator))
    assert comparator.requests == []  # the Comparator is never called

    one, two = planned
    assert one["kinds"] == {"finding": 1, "design_choice": 0, "trivia": 1, "background": 0}
    assert (one["kept_for_comparison"], one["candidate_pairs"], one["calls_planned"]) == (1, 0, 0)
    # d1 and d2 pair with c1 only; c2 is trivia. One paper pair, one call.
    assert (two["kept_for_comparison"], two["candidate_pairs"], two["calls_planned"]) == (2, 2, 1)
    assert (one["concepts_before"], one["concepts_after"]) == (6, 4)
    assert two["shared_concept_ids"] == ["concept_router"]
    assert (one["graph_concepts"], two["graph_concepts"]) == (4, 4)

    report = dev_extract.projection_report(planned)
    assert "one.pdf: claims 2  kinds: finding 1, design_choice 0, trivia 1, background 0" in report
    assert "kept for comparison 2  candidate pairs 2  Comparator calls planned 1" in report
    assert "Routers <- Routers (1)  router (1)" in report
    assert "cos(Routers, router) = 1.000" in report
    assert "cos(Sparse Routing, Token Routing) = 0.960" in report
    assert "Pruning <-" not in report  # cosine 0.9 is below 0.92
    assert "shared ids: concept_router" in report


def _ledger(path, rows):
    path.mkdir(parents=True)
    (path / "usage.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_cost_basis_uses_the_newest_ledger_with_five_uncached_compare_rows(tmp_path):
    compare = lambda cost, status="ok": {"purpose": "compare_pairs", "status": status,  # noqa: E731
                                         "cost_usd": cost}
    _ledger(tmp_path / "20260101T000000Z-old", [compare(1.0)] * 6)
    _ledger(tmp_path / "20260201T000000Z-mid", [compare(0.01), compare(0.03)] * 2 + [
        compare(0.02), compare(0.0, "cache_hit"), compare(None, "http_500"),
        {"purpose": "verify_contradiction", "status": "ok", "cost_usd": 5.0},
    ])
    _ledger(tmp_path / "20260301T000000Z-new", [compare(0.5)] * 4)
    (tmp_path / "20260401T000000Z-empty").mkdir()

    basis = dev_common.compare_cost_basis(tmp_path)
    assert basis["ledger"].endswith(os.path.join("20260201T000000Z-mid", "usage.jsonl"))
    assert basis["rows"] == 5 and abs(basis["mean_usd"] - 0.02) < 1e-12
    assert dev_common.compare_cost_basis(tmp_path / "missing") is None

    report = dev_extract.cost_report(40, basis)
    assert "5 compare_pairs rows not served from the cache, mean USD 0.020000" in report
    assert "40 planned calls x mean = USD 0.8000" in report
    assert "USD 0.0800 (assumption: 10% of the projected Comparator cost)" in report
    assert "total: USD 0.8800" in report
    assert "no projection" in dev_extract.cost_report(40, None)
