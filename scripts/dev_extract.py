"""Run the PDF parser and the Extractor only, for claim development.

Usage:
    python scripts/dev_extract.py --pdf PATH [--pdf PATH ...] [--max-usd 1.00] [--project]

Makes live Azure OpenAI calls when run (extraction and embeddings); the
response cache is on, so a rerun with unchanged prompts costs nothing. The
paper id is ``pdf-`` plus the first 12 hex characters of the PDF's sha256,
so cache keys stay stable across runs. Never touches Neo4j.

Writes ``runs/<run_id>/claims_dev.jsonl`` and prints per paper: chunks,
claims, verified quote share, the detected headings with their canonical
section, claims per derived section beside the model's labels, claims per
section source, truncation retries and splits, calls and cost.

``--project`` then runs the claim kind classifier, concept merging and
Comparator candidate selection with the real settings across the given
papers in upload order (each paper against the papers before it), without
calling the Comparator. It prints per paper the claims, claims per kind,
claims kept for comparison, candidate pairs, planned Comparator calls and
the concept merges, then a projected Comparator cost: planned calls times
the mean cost of compare_pairs rows not served from the cache, from the
newest ledger under runs/ with at least 5 such rows. Writes
``projection_dev.json``. The classifier gets each PDF's file name as the
paper title, since this script does not extract paper metadata.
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
from src.agents.claim_classifier import kind_filter  # noqa: E402
from src.agents.extractor import chunks_to_dicts  # noqa: E402
from src.core.config import CLAIM_KINDS, get_settings  # noqa: E402
from src.core.log_format import configure_logging  # noqa: E402
from src.graph.concept_merge import MergeGroup, merge_concepts  # noqa: E402
from src.graph.schema import Claim, Concept  # noqa: E402
from src.ingestion.pdf_parser import parse_pdf_document  # noqa: E402
from src.ingestion.sections import SectionMap  # noqa: E402

# Contradiction-check allowance as a share of the projected Comparator cost.
CHECK_ALLOWANCE_SHARE = 0.10
Item = tuple[Claim, list[Concept]]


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
        "section_model": claim.section_model,
        "section_source": claim.section_source,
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
    section_map: SectionMap | None = None,
) -> str:
    derived = Counter(c.section for c in claims)
    model = Counter(c.section_model or c.section for c in claims)
    sources = Counter(c.section_source for c in claims)
    verified = sum(c.quote_verified for c in claims)
    share = f"{verified / len(claims):.1%}" if claims else "n/a"
    per_section = ", ".join(
        f"{s} {derived[s]} / {model[s]}" for s in sorted(set(derived) | set(model))
    ) or "none"
    per_source = ", ".join(f"{s} {n}" for s, n in sorted(sources.items())) or "none"
    stats = stats or {}
    return (
        f"{pdf.name}: chunks {chunk_count}  claims {len(claims)}  "
        f"verified quotes {verified} ({share})\n"
        f"{headings_summary(section_map)}"
        f"  per section (derived / model): {per_section}\n"
        f"  section source: {per_source}\n"
        f"  truncation: retries {stats.get('retries', 0)}  splits {stats.get('splits', 0)}  "
        f"halves skipped {stats.get('halves_skipped', 0)}\n"
        f"  {dev_common.format_totals(usage)}"
    )


def headings_summary(section_map: SectionMap | None) -> str:
    """Lines listing the detected headings with their canonical section."""
    if section_map is None:
        return "  headings: none detected\n"
    if section_map.usable:
        used = "used"
    else:
        minimum = get_settings().section_min_headings
        used = f"not used, needs {minimum} numbered top-level headings from 1"
    lines = [
        f"  headings: {len(section_map.headings)} detected ({used}); "
        f"text before the first counts as {section_map.lead_section}\n"
    ]
    lines += [f"    {h.text} -> {h.section}\n" for h in section_map.headings]
    return "".join(lines)


async def extract_paper_items(
    agent, pdf: Path
) -> tuple[str, int, list[Item], dict[str, int], SectionMap | None]:
    """Return (paper id, chunk count, (claim, concepts) items, truncation stats, headings)."""
    pdf_bytes = pdf.read_bytes()
    paper_id = paper_id_for(pdf_bytes)
    parsed = await parse_pdf_document(pdf_bytes, paper_id)
    items = [
        item async for item in agent.run(
            paper_id, chunks=chunks_to_dicts(parsed.chunks), section_map=parsed.section_map
        )
    ]
    return paper_id, len(parsed.chunks), items, dict(agent.last_stats), parsed.section_map


async def extract_paper(
    agent, pdf: Path
) -> tuple[str, int, list[Claim], dict[str, int], SectionMap | None]:
    """Return (paper id, chunk count, claims, truncation stats, headings)."""
    paper_id, chunk_count, items, stats, section_map = await extract_paper_items(agent, pdf)
    return paper_id, chunk_count, [claim for claim, _ in items], stats, section_map


# ---------------------------------------------------------------------------
# --project: kinds, concept merges, candidate selection and projected cost
# ---------------------------------------------------------------------------


async def project_papers(
    papers: list[tuple[str, str, list[Item]]], classifier, comparator
) -> list[dict[str, Any]]:
    """Plan the pipeline for (name, paper id, items) papers in upload order.

    Each paper's claims are classified, its concepts merged with the real
    ``concept_merge_threshold``, and its claims compared (selection only)
    against the classified claims of the papers before it with the kind
    filter, as the Cartographer would. Merged concepts join the earlier
    papers' concepts by id, as Neo4j MERGE would.
    """
    settings = get_settings()
    keep = kind_filter(settings)
    titles = {paper_id: name for name, paper_id, _ in papers}
    earlier: list[Claim] = []
    graph_ids: set[str] = set()
    planned: list[dict[str, Any]] = []
    for name, paper_id, items in papers:
        claims = await classifier.classify([c for c, _ in items], titles)
        merge = merge_concepts(
            [(claim, concepts) for claim, (_, concepts) in zip(claims, items)],
            settings.concept_merge_threshold,
        )
        ids = {group.concept.id for group in merge.groups}
        shared = sorted(ids & graph_ids)
        graph_ids |= ids
        batches = comparator.select_candidates(claims, earlier, keep) if earlier else []
        kinds = Counter(c.kind for c in claims)
        planned.append({
            "pdf": name,
            "paper_id": paper_id,
            "claims": len(claims),
            "kinds": {kind: kinds.get(kind, 0) for kind in CLAIM_KINDS},
            "kept_for_comparison": sum(1 for c in claims if keep(c)),
            "candidate_pairs": sum(len(batch) for batch in batches),
            "calls_planned": len(batches),
            "concepts_before": merge.concepts_before,
            "concepts_after": merge.concepts_after,
            "graph_concepts": len(graph_ids),
            "shared_concept_ids": shared,
            "merged_groups": merge.merged_groups,
        })
        earlier.extend(claims)
    return planned


def group_lines(group: MergeGroup) -> list[str]:
    """One merged group: members with counts, then the cosine of each member pair."""
    from src.agents.base_agent import BaseAgent

    members = "  ".join(f"{name} ({count})" for name, count, _ in group.members)
    lines = [f"    {group.concept.name} <- {members}"]
    for i, (name_a, _, vec_a) in enumerate(group.members):
        for name_b, _, vec_b in group.members[i + 1 :]:
            cosine = (
                f"{BaseAgent.cosine_similarity(vec_a, vec_b):.3f}" if vec_a and vec_b else "n/a"
            )
            lines.append(f"      cos({name_a}, {name_b}) = {cosine}")
    return lines


def projection_report(planned: list[dict[str, Any]]) -> str:
    lines = ["Projection (no Comparator calls made):"]
    for p in planned:
        kinds = ", ".join(f"{k} {n}" for k, n in p["kinds"].items())
        lines += [
            f"{p['pdf']}: claims {p['claims']}  kinds: {kinds}",
            f"  kept for comparison {p['kept_for_comparison']}  candidate pairs "
            f"{p['candidate_pairs']}  Comparator calls planned {p['calls_planned']}",
            f"  concepts before merge {p['concepts_before']}  after {p['concepts_after']}  "
            f"graph concepts after this paper {p['graph_concepts']}  shared with earlier "
            f"papers {len(p['shared_concept_ids'])}",
        ]
        if p["shared_concept_ids"]:
            lines.append(f"    shared ids: {', '.join(p['shared_concept_ids'])}")
        for group in p["merged_groups"]:
            lines += group_lines(group)
    return "\n".join(lines)


def project_cost(calls: int, basis: dict[str, Any] | None) -> dict[str, Any] | None:
    """Projected Comparator cost plus the contradiction-check allowance."""
    if basis is None:
        return None
    comparator = calls * basis["mean_usd"]
    checks = comparator * CHECK_ALLOWANCE_SHARE
    return {"calls": calls, "comparator_usd": comparator, "check_allowance_usd": checks,
            "total_usd": comparator + checks}


def cost_report(calls: int, basis: dict[str, Any] | None) -> str:
    cost = project_cost(calls, basis)
    if cost is None:
        return (
            f"Projected Comparator cost: no ledger under runs/ has at least "
            f"{dev_common.MIN_COST_ROWS} compare_pairs rows not served from the cache; "
            f"{calls} calls planned, no projection."
        )
    return "\n".join([
        f"Projected Comparator cost basis: {basis['ledger']}, {basis['rows']} compare_pairs "
        f"rows not served from the cache, mean USD {basis['mean_usd']:.6f} per call",
        f"  Comparator: {calls} planned calls x mean = USD {cost['comparator_usd']:.4f}",
        f"  contradiction checks: USD {cost['check_allowance_usd']:.4f} "
        f"(assumption: {CHECK_ALLOWANCE_SHARE:.0%} of the projected Comparator cost)",
        f"  total: USD {cost['total_usd']:.4f}",
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, action="append", required=True)
    parser.add_argument("--max-usd", type=float, default=1.00)
    parser.add_argument(
        "--project", action="store_true",
        help="classify, merge concepts and plan Comparator calls; print a projected cost",
    )
    args = parser.parse_args()
    configure_logging()

    dev_common.prepare_env(args.max_usd, "dev-extract")
    from src.agents.claim_classifier import ClaimClassifierAgent
    from src.agents.comparator import ComparatorAgent
    from src.agents.extractor import ExtractorAgent
    from src.core.ledger import get_ledger

    ledger = get_ledger()
    agent = ExtractorAgent()
    ledger.run_dir.mkdir(parents=True, exist_ok=True)
    out_path = ledger.run_dir / "claims_dev.jsonl"
    done: list[tuple[Path, str, int, list[Claim], dict[str, int], SectionMap | None]] = []
    extracted: list[tuple[str, str, list[Item]]] = []
    planned: list[dict[str, Any]] = []
    status = 0

    async def go() -> None:
        try:
            with out_path.open("w", encoding="utf-8") as out:
                for pdf in args.pdf:
                    paper_id, chunk_count, items, stats, section_map = (
                        await extract_paper_items(agent, pdf)
                    )
                    claims = [claim for claim, _ in items]
                    for claim in claims:
                        out.write(json.dumps(claim_row(pdf, claim)) + "\n")
                    done.append((pdf, paper_id, chunk_count, claims, stats, section_map))
                    extracted.append((pdf.name, paper_id, items))
            if args.project:
                classifier, comparator = ClaimClassifierAgent(), ComparatorAgent()
                try:
                    planned.extend(await project_papers(extracted, classifier, comparator))
                finally:
                    await classifier.close()
                    await comparator.close()
        finally:
            await agent.close()

    try:
        asyncio.run(go())
    except BudgetExceededError as exc:
        print(f"Stopped: {exc}. Papers finished before the stop are listed below.")
        status = dev_common.BUDGET_EXIT_CODE

    by_paper = dev_common.totals_by_paper(dev_common.ledger_rows(ledger))
    for pdf, paper_id, chunk_count, claims, stats, section_map in done:
        usage = by_paper.get(paper_id) or dev_common.totals([])
        print(paper_summary(pdf, chunk_count, claims, usage, stats, section_map))
    print(f"Run total: {dev_common.format_totals(dev_common.totals(dev_common.ledger_rows(ledger)))}")
    print(f"Wrote {out_path}")
    if planned:
        calls = sum(p["calls_planned"] for p in planned)
        basis = dev_common.compare_cost_basis(ledger.run_dir.parent)
        print()
        print(projection_report(planned))
        print(cost_report(calls, basis))
        projection_path = ledger.run_dir / "projection_dev.json"
        rows = [{k: v for k, v in p.items() if k != "merged_groups"} for p in planned]
        projection_path.write_text(json.dumps({
            "papers": rows, "basis": basis, "cost": project_cost(calls, basis),
            "check_allowance": f"assumption: {CHECK_ALLOWANCE_SHARE:.0%} of the Comparator cost",
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {projection_path}")
    return status


if __name__ == "__main__":
    sys.exit(main())
