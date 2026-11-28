"""Synthetic corpus: 3 papers, 4 claims each, hand-made 4-d embeddings.

Axes: 0 sleep and memory, 1 caffeine, 2 exercise, 3 unrelated filler.
Cosine values against paper A are chosen so the default comparator
threshold (0.35, strict) gives exactly the pairs in ``EXPECTED_PAIRS``.
"""

from src.graph.schema import Claim

_CLAIMS: dict[str, tuple[str, str, list[float]]] = {
    # id: (paper_id, text, embedding)
    "A1": ("paper-A", "Sleep deprivation impairs memory consolidation.", [1, 0, 0, 0]),
    "A2": ("paper-A", "Caffeine improves reaction time.", [0, 1, 0, 0]),
    "A3": ("paper-A", "Aerobic exercise raises hippocampal volume.", [0, 0, 1, 0]),
    "A4": ("paper-A", "Participants were recruited online.", []),
    "B1": ("paper-B", "Losing sleep reduces next-day recall.", [1, 0, 0, 0]),
    "B2": ("paper-B", "Caffeine offsets memory loss after poor sleep.", [0.6, 0.8, 0, 0]),
    "B3": ("paper-B", "The survey ran for six weeks.", [0, 0, 0, 1]),
    "B4": ("paper-B", "Coffee intake was self-reported.", [0, 0.3, 0, 0.954]),
    "C1": ("paper-C", "Exercise does not change hippocampal volume.", [0, 0, 1, 0]),
    "C2": ("paper-C", "Napping was not measured.", [0.2, 0, 0, 0.98]),
    "C3": ("paper-C", "Exercise effects depend on age.", [0, 0, 0.7071, 0.7071]),
    "C4": ("paper-C", "Data are available on request.", [0, 0, 0, 1]),
}

PAPER_IDS = ("paper-A", "paper-B", "paper-C")


def claims(paper_id: str | None = None) -> list[Claim]:
    """Return fresh Claim objects, optionally for one paper."""
    return [
        Claim(
            id=claim_id,
            paper_id=paper,
            text=text,
            type="finding",
            confidence=0.9,
            section="results",
            embedding=[float(x) for x in vector],
        )
        for claim_id, (paper, text, vector) in _CLAIMS.items()
        if paper_id is None or paper == paper_id
    ]


def others(paper_id: str) -> list[Claim]:
    """Return claims from every paper except ``paper_id``."""
    return [c for c in claims() if c.paper_id != paper_id]


# Paper A as the new paper against B and C, in prefilter order
# (similarity descending, ties kept in input order).
EXPECTED_PAIRS: list[tuple[str, str, float]] = [
    ("A1", "B1", 1.0),
    ("A3", "C1", 1.0),
    ("A2", "B2", 0.8),
    ("A3", "C3", 0.7071),
    ("A1", "B2", 0.6),
]

# What the fake LLM answers per pair. "none" and strength below
# comparator_min_edge_strength (0.15) must be dropped by the comparator.
LLM_VERDICTS: dict[tuple[str, str], tuple[str, float]] = {
    ("A1", "B1"): ("replicates", 0.9),
    ("A3", "C1"): ("contradicts", 0.8),
    ("A2", "B2"): ("supports", 0.7),
    ("A3", "C3"): ("refines", 0.1),
    ("A1", "B2"): ("none", 0.5),
}

EXPECTED_EDGES: set[tuple[str, str, str]] = {
    ("A1", "replicates", "B1"),
    ("A3", "contradicts", "C1"),
    ("A2", "supports", "B2"),
}
