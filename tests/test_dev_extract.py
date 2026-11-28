"""dev_extract: parser plus Extractor only, with a fake client and a patched parser."""

import asyncio
import json

from scripts import dev_extract
from src.agents.extractor import ExtractorAgent
from src.ingestion.pdf_parser import PaperChunk
from tests.fakes import chat_response, fake

TEXT = "The invented model Sigma doubles throughput on benchmark Omega."


def test_extract_paper_and_summary(tmp_path, monkeypatch):
    pdf = tmp_path / "invented.pdf"
    pdf.write_bytes(b"%PDF-fake")

    async def fake_parse(pdf_bytes, paper_id):
        return [PaperChunk(paper_id, 0, TEXT, "results", 9, [1])]

    monkeypatch.setattr(dev_extract, "parse_pdf", fake_parse)
    claim = {"text": "Sigma doubles throughput on Omega.", "type": "finding",
             "confidence": 0.9, "section": "results", "concepts": [],
             "quote": "doubles throughput on benchmark Omega"}
    agent = fake(ExtractorAgent)(responses=[chat_response(json.dumps({"claims": [claim]}))])

    paper_id, chunk_count, claims, stats = asyncio.run(dev_extract.extract_paper(agent, pdf))

    assert paper_id == dev_extract.paper_id_for(b"%PDF-fake") and paper_id.startswith("pdf-")
    assert chunk_count == 1 and claims[0].quote_verified
    row = dev_extract.claim_row(pdf, claims[0])
    assert row["pdf"] == "invented.pdf" and row["quote_verified"] is True
    summary = dev_extract.paper_summary(pdf, chunk_count, claims, {
        "calls": 2, "cache_hits": 0, "failed": 0, "prompt_tokens": 1, "cached_tokens": 0,
        "completion_tokens": 1, "reasoning_tokens": 0, "cost_usd": 0.001, "unpriced_rows": 0,
    }, {**stats, "retries": 1, "splits": 1})
    assert "chunks 1  claims 1  verified quotes 1 (100.0%)" in summary
    assert "per section: results 1" in summary
    assert stats == {"truncated": 0, "retries": 0, "splits": 0, "halves_skipped": 0}
    assert "truncation: retries 1  splits 1  halves skipped 0" in summary
