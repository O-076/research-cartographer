"""File names, column sets and CSV, JSONL and text table helpers for the evaluation kit."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.agents.comparator import (
    CANDIDATES_CUT_FILE,
    COMPARED_PAIRS_FILE,
    DROPPED_CONTRADICTIONS_FILE,
)
from src.core.ledger import MANIFEST_FILE, USAGE_FILE

# Run folder files that export_run.py copies next to its CSV files.
RUN_FILES: tuple[str, ...] = (
    COMPARED_PAIRS_FILE,
    CANDIDATES_CUT_FILE,
    DROPPED_CONTRADICTIONS_FILE,
    USAGE_FILE,
    MANIFEST_FILE,
)

# Files written by export_run.py.
PAPERS_CSV = "papers.csv"
CLAIMS_CSV = "claims.csv"
EDGES_CSV = "edges.csv"
CONCEPTS_CSV = "concepts.csv"
QUESTIONS_CSV = "questions.csv"
SUMMARY_TXT = "summary.txt"

PAPER_COLUMNS: tuple[str, ...] = ("paper_id", "title", "year", "status", "claims")
CLAIM_COLUMNS: tuple[str, ...] = (
    "id", "paper_id", "paper_title", "text", "kind", "quote", "quote_verified",
    "section", "section_model", "section_source", "confidence",
)
EDGE_COLUMNS: tuple[str, ...] = (
    "id", "type", "source_claim_id", "target_claim_id", "source_text", "target_text",
    "source_paper_id", "target_paper_id", "source_paper_title", "target_paper_title",
    "strength", "direction", "reason", "check_reason", "cosine",
)
CONCEPT_COLUMNS: tuple[str, ...] = ("id", "name", "claims", "papers")
QUESTION_COLUMNS: tuple[str, ...] = (
    "id", "question", "novelty_score", "novelty_basis", "status", "related_claim_ids",
)

LIST_SEPARATOR = ";"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Return every non-blank line of a JSONL file as a dict; [] when the file is missing."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    """Return the rows of a CSV file with a header line (a UTF-8 byte order mark is ignored)."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def cell(value: Any) -> str:
    """Return a CSV cell: "" for None, true/false for booleans, joined lists, else str()."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return LIST_SEPARATOR.join(cell(v) for v in value)
    return str(value)


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    """Write rows with exactly ``columns``; a row with another key raises ValueError."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(row.get(key)) for key in row})


def text_table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    """Return left-aligned plain text table lines, two spaces between columns."""
    body = [[cell(v) for v in row] for row in rows]
    widths = [max([len(h), *(len(r[i]) for r in body)]) for i, h in enumerate(header)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths)).rstrip()]
    lines += ["  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip() for r in body]
    return lines
