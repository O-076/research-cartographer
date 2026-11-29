"""Turn a ``GraphManager.get_full_graph()`` snapshot and a run folder into export rows.

The graph has no run id, so a run's scope is the set of papers its run folder
refers to (usage.jsonl ``paper_id``, compared and cut pair paper ids). Pure
functions only; scripts/export_run.py does the reading and writing.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from src.graph.schema import EDGE_TYPE_TO_NEO4J

PAPER_LABEL = "Paper"
CLAIM_LABEL = "Claim"
CONCEPT_LABEL = "Concept"
QUESTION_LABEL = "OpenQuestion"
RELATES_TO = "RELATES_TO"
SEMANTIC_RELATIONSHIPS = frozenset(EDGE_TYPE_TO_NEO4J.values())
EDGE_TYPES: tuple[str, ...] = tuple(EDGE_TYPE_TO_NEO4J)


@dataclass
class RunExport:
    """Rows for the export CSV files plus what the run scope left out."""

    papers: list[dict[str, Any]]
    claims: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    concepts: list[dict[str, Any]]
    questions: list[dict[str, Any]]
    left_out: dict[str, int] = field(default_factory=dict)
    edges_without_pair: int = 0
    edges_outcome_differs: int = 0


def pair_key(claim_a_id: str, claim_b_id: str) -> frozenset[str]:
    """Unordered key of a claim pair."""
    return frozenset((claim_a_id, claim_b_id))


def run_paper_ids(*row_sets: Iterable[dict[str, Any]]) -> set[str]:
    """Paper ids named in run files: ``paper_id``, ``paper_a_id`` and ``paper_b_id`` values."""
    ids: set[str] = set()
    for rows in row_sets:
        for row in rows:
            for key in ("paper_id", "paper_a_id", "paper_b_id"):
                if row.get(key):
                    ids.add(row[key])
    return ids


def _nodes(graph: dict[str, Any], label: str) -> list[dict[str, Any]]:
    return [n for n in graph.get("nodes", []) if n.get("label") == label]


def build_export(
    graph: dict[str, Any],
    compared_rows: list[dict[str, Any]],
    paper_ids: set[str] | None,
) -> RunExport:
    """Return export rows for the papers in ``paper_ids`` (every paper when None).

    Claims are kept when their paper is in scope; semantic edges when both
    claims are; concepts when at least one kept claim relates to them;
    questions when one of their related claims is kept. With ``paper_ids``
    None every concept and question is kept. Edge direction (ab or ba) and
    cosine come from the edge's row in compared_pairs.jsonl, matched on the
    unordered claim pair.
    """
    papers = _nodes(graph, PAPER_LABEL)
    claims = _nodes(graph, CLAIM_LABEL)
    concepts = _nodes(graph, CONCEPT_LABEL)
    questions = _nodes(graph, QUESTION_LABEL)
    edges = graph.get("edges", [])
    whole = paper_ids is None

    titles = {p["id"]: p.get("title") or "" for p in papers}
    kept_papers = [p for p in papers if whole or p["id"] in paper_ids]
    kept_claims = [c for c in claims if whole or c.get("paper_id") in paper_ids]
    claim_by_id = {c["id"]: c for c in kept_claims}

    compared = {pair_key(r["claim_a_id"], r["claim_b_id"]): r for r in compared_rows}
    semantic = [e for e in edges if e.get("rel_type") in SEMANTIC_RELATIONSHIPS]
    edge_rows: list[dict[str, Any]] = []
    without_pair = differs = 0
    for edge in semantic:
        source, target = claim_by_id.get(edge["source"]), claim_by_id.get(edge["target"])
        if source is None or target is None:
            continue
        row = compared.get(pair_key(edge["source"], edge["target"]))
        if row is None:
            without_pair += 1
        elif row.get("outcome") != edge.get("type"):
            differs += 1
        edge_rows.append({
            "id": edge["id"],
            "type": edge.get("type") or edge["rel_type"].lower(),
            "source_claim_id": source["id"],
            "target_claim_id": target["id"],
            "source_text": source.get("text", ""),
            "target_text": target.get("text", ""),
            "source_paper_id": source.get("paper_id", ""),
            "target_paper_id": target.get("paper_id", ""),
            "source_paper_title": titles.get(source.get("paper_id"), ""),
            "target_paper_title": titles.get(target.get("paper_id"), ""),
            "strength": edge.get("strength"),
            "direction": "" if row is None else (
                "ab" if row["claim_a_id"] == source["id"] else "ba"
            ),
            "reason": edge.get("reasoning", ""),
            "check_reason": edge.get("check_reason", ""),
            "cosine": None if row is None else row.get("cosine"),
        })

    concept_claims: dict[str, set[str]] = defaultdict(set)
    concept_papers: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        if edge.get("rel_type") == RELATES_TO and edge["source"] in claim_by_id:
            concept_claims[edge["target"]].add(edge["source"])
            concept_papers[edge["target"]].add(claim_by_id[edge["source"]].get("paper_id", ""))
    kept_concepts = [c for c in concepts if whole or concept_claims.get(c["id"])]
    kept_questions = [
        q for q in questions
        if whole or any(cid in claim_by_id for cid in q.get("related_claim_ids") or [])
    ]

    claim_counts = Counter(c.get("paper_id") for c in kept_claims)
    return RunExport(
        papers=sorted(
            (
                {
                    "paper_id": p["id"],
                    "title": p.get("title") or "",
                    "year": p.get("year"),
                    "status": p.get("status"),
                    "claims": claim_counts.get(p["id"], 0),
                }
                for p in kept_papers
            ),
            key=lambda r: r["paper_id"],
        ),
        claims=sorted(
            (
                {
                    "id": c["id"],
                    "paper_id": c.get("paper_id", ""),
                    "paper_title": titles.get(c.get("paper_id"), ""),
                    "text": c.get("text", ""),
                    "kind": c.get("kind", ""),
                    "quote": c.get("quote", ""),
                    "quote_verified": c.get("quote_verified"),
                    "section": c.get("section", ""),
                    "section_model": c.get("section_model"),
                    "section_source": c.get("section_source", ""),
                    "confidence": c.get("confidence"),
                }
                for c in kept_claims
            ),
            key=lambda r: (r["paper_id"], r["id"]),
        ),
        edges=sorted(edge_rows, key=lambda r: (r["type"], r["id"])),
        concepts=sorted(
            (
                {
                    "id": c["id"],
                    "name": c.get("name", ""),
                    "claims": len(concept_claims.get(c["id"], ())),
                    "papers": len(concept_papers.get(c["id"], ())),
                }
                for c in kept_concepts
            ),
            key=lambda r: (-r["claims"], r["name"], r["id"]),
        ),
        questions=sorted(
            (
                {
                    "id": q["id"],
                    "question": q.get("question", ""),
                    "novelty_score": q.get("novelty_score"),
                    "novelty_basis": q.get("novelty_basis", ""),
                    "status": q.get("status", ""),
                    "related_claim_ids": list(q.get("related_claim_ids") or []),
                }
                for q in kept_questions
            ),
            key=lambda r: (-(r["novelty_score"] or 0.0), r["id"]),
        ),
        left_out={
            "papers": len(papers) - len(kept_papers),
            "claims": len(claims) - len(kept_claims),
            "edges": len(semantic) - len(edge_rows),
            "concepts": len(concepts) - len(kept_concepts),
            "questions": len(questions) - len(kept_questions),
        },
        edges_without_pair=without_pair,
        edges_outcome_differs=differs,
    )


def counts(values: Iterable[Any]) -> list[tuple[str, int]]:
    """Return (value, count) pairs sorted by value; None and "" count as "(none)"."""
    tally = Counter("(none)" if v in (None, "") else str(v) for v in values)
    return sorted(tally.items())
