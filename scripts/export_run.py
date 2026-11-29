"""Export one run: the graph content it touched, its run files and a summary.

Usage:
    python scripts/export_run.py --run runs/<run_id> --out <dir> [--all-papers]

Read-only. Loads ``.env`` like the app and reads Neo4j once through
``GraphManager.get_full_graph()``, so RC_NEO4J_USE_CERTIFI and NEO4J_DATABASE
apply as in the app. Makes no model calls and creates no run folder.

The graph has no run id. By default the export keeps the papers the run
folder refers to (usage.jsonl paper_id, compared and cut pair paper ids) and
counts what it left out; ``--all-papers`` keeps the whole graph. Clearing the
database before a run (scripts/db_clear.py) makes the two the same.

Writes papers.csv, claims.csv, edges.csv, concepts.csv, questions.csv and
summary.txt to --out, and copies compared_pairs.jsonl, candidates_cut.jsonl,
dropped_contradictions.jsonl, usage.jsonl and manifest.json from the run
folder when they exist.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import usage_report  # noqa: E402
from src.agents.comparator import (  # noqa: E402
    CANDIDATES_CUT_FILE,
    COMPARED_PAIRS_FILE,
    DROPPED_CONTRADICTIONS_FILE,
)
from src.agents.pair_outcomes import BATCH_FAILED, BUDGET_SKIPPED  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.ledger import MANIFEST_FILE, USAGE_FILE  # noqa: E402
from src.core.log_format import configure_logging  # noqa: E402
from src.core.prices import Prices, load_prices, row_cost  # noqa: E402
from src.eval import files  # noqa: E402
from src.eval.export import RunExport, build_export, counts, run_paper_ids  # noqa: E402

NEVER_SAMPLED = (BATCH_FAILED, BUDGET_SKIPPED)


def load_run(run_dir: Path) -> dict[str, Any]:
    """Read the run files that the export and the summary use."""
    manifest_path = run_dir / MANIFEST_FILE
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    return {
        "manifest": manifest,
        "compared": files.read_jsonl(run_dir / COMPARED_PAIRS_FILE),
        "cut": files.read_jsonl(run_dir / CANDIDATES_CUT_FILE),
        "dropped": files.read_jsonl(run_dir / DROPPED_CONTRADICTIONS_FILE),
        "usage": files.read_jsonl(run_dir / USAGE_FILE),
    }


def cost_lines(usage_rows: list[dict[str, Any]], prices: Prices) -> list[str]:
    """Totals and cost per (agent, purpose, model), priced from config/prices.json."""
    groups: dict[tuple[str, str, str], dict] = defaultdict(usage_report.new_totals)
    total = usage_report.new_totals()
    unpriced: dict[str, int] = defaultdict(int)
    for row in usage_rows:
        cost = row_cost(row, prices)
        model = row.get("model") or "(none)"
        if cost is None:
            unpriced[model] += 1
        key = (row.get("agent") or "(none)", row.get("purpose") or "(none)", model)
        usage_report.add(groups[key], row, cost)
        usage_report.add(total, row, cost)
    header = ("agent", "purpose", "model", *usage_report.COUNTERS)
    body = [
        [*key, *(usage_report.fmt(t[c]) for c in usage_report.COUNTERS)]
        for key, t in sorted(groups.items())
    ]
    body.append(["total", "", "", *(usage_report.fmt(total[c]) for c in usage_report.COUNTERS)])
    lines = files.text_table(header, body)
    if unpriced:
        listed = ", ".join(f"{m} ({n} rows)" for m, n in sorted(unpriced.items()))
        lines.append(f"No price in config/prices.json, cost not included: {listed}")
    return lines


def _section(title: str, lines: list[str]) -> list[str]:
    return ["", title, *lines]


def _count_table(name: str, values: list[Any]) -> list[str]:
    return files.text_table((name, "count"), counts(values)) + [f"total  {len(values)}"]


def summary_text(
    run_dir: Path,
    run: dict[str, Any],
    export: RunExport,
    scope_note: str,
    missing: list[str],
    prices: Prices,
) -> str:
    """Return the text of summary.txt."""
    run_id = run["manifest"].get("run_id") or run_dir.name
    per_paper: dict[str, list[Any]] = {}
    for claim in export.claims:
        per_paper.setdefault(claim["paper_id"], [claim["paper_title"], 0])[1] += 1
    outcomes = [r.get("outcome") for r in run["compared"]]
    never = ", ".join(f"{o} {outcomes.count(o)}" for o in NEVER_SAMPLED)
    lines = [
        f"Run: {run_id}",
        f"Run folder: {run_dir}",
        f"Scope: {scope_note}",
        "Left out of the graph by the scope: "
        + ", ".join(f"{k} {v}" for k, v in export.left_out.items()),
        f"Exported: papers {len(export.papers)}, claims {len(export.claims)}, "
        f"edges {len(export.edges)}, concepts {len(export.concepts)}, "
        f"questions {len(export.questions)}",
        "Missing run files: " + (", ".join(missing) if missing else "none"),
    ]
    lines += _section(
        "Claims per paper",
        files.text_table(
            ("paper_id", "title", "claims"),
            [(pid, title, n) for pid, (title, n) in sorted(per_paper.items())],
        ),
    )
    lines += _section("Claims per kind", _count_table("kind", [c["kind"] for c in export.claims]))
    lines += _section(
        "Claims per section", _count_table("section", [c["section"] for c in export.claims])
    )
    lines += _section("Edges per type", _count_table("type", [e["type"] for e in export.edges]))
    lines += [
        f"Edges with no compared_pairs.jsonl row: {export.edges_without_pair}",
        f"Edges whose compared_pairs.jsonl outcome differs from the graph type: "
        f"{export.edges_outcome_differs}",
    ]
    lines += _section("Compared pairs per outcome", _count_table("outcome", outcomes))
    lines.append(f"Never sampled by sample_eval.py: {never}")
    lines += _section(
        "Cut pairs per reason", _count_table("reason", [r.get("reason") for r in run["cut"]])
    )
    lines += _section(
        "Dropped contradictions per drop",
        _count_table("drop", [r.get("drop") for r in run["dropped"]]),
    )
    lines += _section(
        "Questions per novelty_basis",
        _count_table("novelty_basis", [q["novelty_basis"] for q in export.questions]),
    )
    lines += _section(
        "Cost per agent, purpose and model (USD from config/prices.json)",
        cost_lines(run["usage"], prices),
    )
    return "\n".join(lines) + "\n"


def write_export(
    run_dir: Path,
    out_dir: Path,
    graph: dict[str, Any],
    all_papers: bool = False,
    prices: Prices | None = None,
) -> RunExport:
    """Write the export files for ``graph`` and the run folder; return the rows."""
    run = load_run(run_dir)
    paper_ids = None if all_papers else run_paper_ids(run["usage"], run["compared"], run["cut"])
    export = build_export(graph, run["compared"], paper_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    files.write_csv(out_dir / files.PAPERS_CSV, files.PAPER_COLUMNS, export.papers)
    files.write_csv(out_dir / files.CLAIMS_CSV, files.CLAIM_COLUMNS, export.claims)
    files.write_csv(out_dir / files.EDGES_CSV, files.EDGE_COLUMNS, export.edges)
    files.write_csv(out_dir / files.CONCEPTS_CSV, files.CONCEPT_COLUMNS, export.concepts)
    files.write_csv(out_dir / files.QUESTIONS_CSV, files.QUESTION_COLUMNS, export.questions)
    missing = []
    for name in files.RUN_FILES:
        if (run_dir / name).is_file():
            shutil.copyfile(run_dir / name, out_dir / name)
        else:
            missing.append(name)
    scope_note = (
        "whole graph (--all-papers)" if all_papers
        else f"papers the run folder refers to ({len(paper_ids)})"
    )
    text = summary_text(
        run_dir, run, export, scope_note, missing, load_prices() if prices is None else prices
    )
    (out_dir / files.SUMMARY_TXT).write_text(text, encoding="utf-8")
    return export


async def fetch_graph() -> dict[str, Any]:
    """Read the whole graph once; GraphManager.from_env applies the Neo4j settings."""
    from src.graph.graph_manager import GraphManager

    graph = GraphManager.from_env()
    try:
        return await graph.get_full_graph()
    finally:
        await graph.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="run folder, runs/<run_id>")
    parser.add_argument("--out", type=Path, required=True, help="export folder to write")
    parser.add_argument(
        "--all-papers", action="store_true", help="export the whole graph, not only the run's papers"
    )
    args = parser.parse_args()
    configure_logging()
    if not args.run.is_dir():
        print(f"Not a run folder: {args.run}")
        return 2
    if args.out.resolve() == args.run.resolve():
        print("--out must differ from --run")
        return 2

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    get_settings.cache_clear()
    graph = asyncio.run(fetch_graph())
    export = write_export(args.run, args.out, graph, args.all_papers)
    print(
        f"Exported papers {len(export.papers)}, claims {len(export.claims)}, "
        f"edges {len(export.edges)}, concepts {len(export.concepts)}, "
        f"questions {len(export.questions)} to {args.out}"
    )
    print(f"Summary: {args.out / files.SUMMARY_TXT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
