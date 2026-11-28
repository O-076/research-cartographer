"""Run the PDF parser and the Extractor only, for claim development.

Usage:
    python scripts/dev_extract.py --pdf PATH [--pdf PATH ...] [--max-usd 1.00]

Makes live Azure OpenAI calls when run (extraction and embeddings); the
response cache is on, so a rerun with unchanged prompts costs nothing. The
paper id is ``pdf-`` plus the first 12 hex characters of the PDF's sha256,
so cache keys stay stable across runs. Never touches Neo4j.

Writes ``runs/<run_id>/claims_dev.jsonl`` and prints per paper: chunks,
claims, claims per section, verified quote share, truncation retries and
splits, calls and cost.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import dev_common  # noqa: E402
from src.agents.base_agent import BudgetExceededError  # noqa: E402
from src.agents.extractor import chunks_to_dicts  # noqa: E402
from src.core.log_format import configure_logging  # noqa: E402
from src.graph.schema import Claim  # noqa: E402
from src.ingestion.pdf_parser import parse_pdf  # noqa: E402


def paper_id_for(pdf_bytes: bytes) -> str:
    return "pdf-" + hashlib.sha256(pdf_bytes).hexdigest()[:12]


def claim_row(pdf: Path, claim: Claim) -> dict[str, Any]:
    return {
        "pdf": pdf.name,
        "paper_id": claim.paper_id,
        "claim_id": claim.id,
        "text": claim.text,
        "type": claim.type,
        "section": claim.section,
        "confidence": claim.confidence,
        "quote": claim.quote,
        "quote_verified": claim.quote_verified,
        "quote_char_offset": claim.quote_char_offset,
        "source_chunk_text": claim.source_chunk_text,
    }


def paper_summary(
    pdf: Path,
    chunk_count: int,
    claims: list[Claim],
    usage: dict,
    stats: dict[str, int] | None = None,
) -> str:
    sections = Counter(c.section for c in claims)
    verified = sum(c.quote_verified for c in claims)
    share = f"{verified / len(claims):.1%}" if claims else "n/a"
    per_section = ", ".join(f"{s} {n}" for s, n in sorted(sections.items())) or "none"
    stats = stats or {}
    return (
        f"{pdf.name}: chunks {chunk_count}  claims {len(claims)}  "
        f"verified quotes {verified} ({share})\n"
        f"  per section: {per_section}\n"
        f"  truncation: retries {stats.get('retries', 0)}  splits {stats.get('splits', 0)}  "
        f"halves skipped {stats.get('halves_skipped', 0)}\n"
        f"  {dev_common.format_totals(usage)}"
    )


async def extract_paper(
    agent, pdf: Path
) -> tuple[str, int, list[Claim], dict[str, int]]:
    """Return (paper id, chunk count, claims, the Extractor's truncation stats)."""
    pdf_bytes = pdf.read_bytes()
    paper_id = paper_id_for(pdf_bytes)
    chunks = await parse_pdf(pdf_bytes, paper_id)
    claims = [c async for c, _ in agent.run(paper_id, chunks=chunks_to_dicts(chunks))]
    return paper_id, len(chunks), claims, dict(agent.last_stats)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, action="append", required=True)
    parser.add_argument("--max-usd", type=float, default=1.00)
    args = parser.parse_args()
    configure_logging()

    dev_common.prepare_env(args.max_usd, "dev-extract")
    from src.agents.extractor import ExtractorAgent
    from src.core.ledger import get_ledger

    ledger = get_ledger()
    agent = ExtractorAgent()
    ledger.run_dir.mkdir(parents=True, exist_ok=True)
    out_path = ledger.run_dir / "claims_dev.jsonl"
    done: list[tuple[Path, str, int, list[Claim], dict[str, int]]] = []
    status = 0

    async def go() -> None:
        try:
            with out_path.open("w", encoding="utf-8") as out:
                for pdf in args.pdf:
                    paper_id, chunk_count, claims, stats = await extract_paper(agent, pdf)
                    for claim in claims:
                        out.write(json.dumps(claim_row(pdf, claim)) + "\n")
                    done.append((pdf, paper_id, chunk_count, claims, stats))
        finally:
            await agent.close()

    try:
        asyncio.run(go())
    except BudgetExceededError as exc:
        print(f"Stopped: {exc}. Papers finished before the stop are listed below.")
        status = dev_common.BUDGET_EXIT_CODE

    by_paper = dev_common.totals_by_paper(dev_common.ledger_rows(ledger))
    for pdf, paper_id, chunk_count, claims, stats in done:
        usage = by_paper.get(paper_id) or dev_common.totals([])
        print(paper_summary(pdf, chunk_count, claims, usage, stats))
    print(f"Run total: {dev_common.format_totals(dev_common.totals(dev_common.ledger_rows(ledger)))}")
    print(f"Wrote {out_path}")
    return status


if __name__ == "__main__":
    sys.exit(main())
