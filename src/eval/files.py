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

# Blinded files written by sample_eval.py (and dev_keys.py for edges), their
# item prefixes and the key file written next to each one.
CLAIMS_SAMPLE = "claims_sample.csv"
EDGES_SAMPLE = "edges_sample.csv"
REJECTED_SAMPLE = "rejected_sample.csv"
CUT_SAMPLE = "cut_sample.csv"
DROPPED_SAMPLE = "contradictions_dropped.csv"
SAMPLE_PREFIX: dict[str, str] = {
    CLAIMS_SAMPLE: "C",
    EDGES_SAMPLE: "E",
    REJECTED_SAMPLE: "R",
    CUT_SAMPLE: "K",
    DROPPED_SAMPLE: "D",
}
KEY_PREFIX = "key_"
SAMPLE_MANIFEST = "sample_manifest.json"

CLAIM_SAMPLE_COLUMNS: tuple[str, ...] = ("item", "paper", "claim", "quote", "quote_verified")
EDGE_SAMPLE_COLUMNS: tuple[str, ...] = ("item", "system_type", "claim_a", "claim_b", "papers_a_to_b")
PAIR_SAMPLE_COLUMNS: tuple[str, ...] = ("item", "claim_a", "claim_b", "papers")
CLAIM_KEY_COLUMNS: tuple[str, ...] = (
    "item", "claim_id", "paper_id", "paper", "system_outcome", "quote_verified", "section",
    "stratum", "stratum_population", "stratum_sample",
)
PAIR_KEY_COLUMNS: tuple[str, ...] = (
    "item", "edge_id", "claim_a_id", "claim_b_id", "system_outcome", "strength", "cosine",
    "band", "stratum", "stratum_population", "stratum_sample",
)
SAMPLE_COLUMNS: dict[str, tuple[str, ...]] = {
    CLAIMS_SAMPLE: CLAIM_SAMPLE_COLUMNS,
    EDGES_SAMPLE: EDGE_SAMPLE_COLUMNS,
    REJECTED_SAMPLE: PAIR_SAMPLE_COLUMNS,
    CUT_SAMPLE: PAIR_SAMPLE_COLUMNS,
    DROPPED_SAMPLE: PAIR_SAMPLE_COLUMNS,
}
DIRECTED_PAPERS = "{a} -> {b}"
PAIR_PAPERS = "{a} | {b}"


def key_name(sample_name: str) -> str:
    """Name of the key file for a blinded sample file."""
    return KEY_PREFIX + sample_name


def key_columns(sample_name: str) -> tuple[str, ...]:
    """Columns of the key file for a blinded sample file."""
    return CLAIM_KEY_COLUMNS if sample_name == CLAIMS_SAMPLE else PAIR_KEY_COLUMNS


def item_ids(prefix: str, count: int) -> list[str]:
    """Return ``count`` item ids: C01, C02, ... (three digits from 100 items on)."""
    width = max(2, len(str(count)))
    return [f"{prefix}{number:0{width}d}" for number in range(1, count + 1)]


def write_sample(
    out_dir: Path,
    sample_name: str,
    blinded: Iterable[Mapping[str, Any]],
    keys: Iterable[Mapping[str, Any]],
) -> None:
    """Write a blinded sample file and its key file."""
    write_csv(out_dir / sample_name, SAMPLE_COLUMNS[sample_name], blinded)
    write_csv(out_dir / key_name(sample_name), key_columns(sample_name), keys)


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
