"""Summarize a run's usage ledger.

Usage:
    python scripts/usage_report.py              # latest run under runs/
    python scripts/usage_report.py runs/<run_id>

Prints totals and cost by model, by agent and purpose, per paper, and per
paper and purpose, with reasoning tokens as a separate column and the prompt
cache hit rate. Cost is computed from config/prices.json (USD per 1M tokens,
cached prompt tokens at the cached rate, reasoning tokens inside completion
tokens at the output rate). Rows whose deployment has no price are counted
but left out of the cost, and the deployments are listed.

Response cache hits (status "cache_hit", RC_LLM_CACHE) are counted in the
hits column, not in calls or tokens; saved_usd is what they would have cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.prices import Prices, load_prices, row_cost  # noqa: E402

COUNTERS = (
    "calls", "hits", "failed", "prompt", "cached", "completion", "reasoning",
    "cost_usd", "saved_usd",
)
CACHE_HIT = "cache_hit"


def latest_run(runs_dir: Path) -> Path:
    runs = sorted(p for p in runs_dir.iterdir() if (p / "usage.jsonl").is_file())
    if not runs:
        sys.exit(f"No runs with usage.jsonl under {runs_dir}")
    return runs[-1]


def load_rows(run_dir: Path) -> list[dict]:
    path = run_dir / "usage.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def embedding_deployment(run_dir: Path) -> str | None:
    manifest = run_dir / "manifest.json"
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text(encoding="utf-8")).get("embedding_deployment")


def is_embedding_row(row: dict, embed_model: str | None) -> bool:
    if embed_model:
        return row.get("model") == embed_model
    return "embedding" in (row.get("model") or "")


def new_totals() -> dict:
    return dict.fromkeys(COUNTERS, 0)


def add(totals: dict, row: dict, cost: float | None) -> None:
    if row.get("status") == CACHE_HIT:
        totals["hits"] += 1
        totals["saved_usd"] += cost or 0.0
        return
    totals["calls"] += 1
    if row.get("status") != "ok":
        totals["failed"] += 1
    totals["prompt"] += row.get("prompt_tokens") or 0
    totals["cached"] += row.get("cached_tokens") or 0
    totals["completion"] += row.get("completion_tokens") or 0
    totals["reasoning"] += row.get("reasoning_tokens") or 0
    totals["cost_usd"] += cost or 0.0


def fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def print_table(title: str, key_names: tuple[str, ...], groups: dict) -> None:
    print(f"\n{title}")
    header = [*key_names, *COUNTERS]
    rows = [[*map(str, key), *(fmt(t[c]) for c in COUNTERS)] for key, t in sorted(groups.items())]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for r in rows:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))


def summarize(rows: list[dict], prices: Prices, embed_model: str | None) -> dict:
    """Group rows and price them. Returns the grouped totals."""
    groups: dict = {
        "by_model": defaultdict(new_totals),
        "by_agent_purpose": defaultdict(new_totals),
        "by_paper": defaultdict(new_totals),
        "by_paper_purpose": defaultdict(new_totals),
    }
    chat, embed, total = new_totals(), new_totals(), new_totals()
    unpriced: dict[str, int] = defaultdict(int)
    for row in rows:
        cost = row_cost(row, prices)
        if cost is None:
            unpriced[row.get("model") or "(none)"] += 1
        paper = row.get("paper_id") or "(none)"
        purpose = row.get("purpose") or "(none)"
        add(groups["by_model"][(row.get("model") or "(none)",)], row, cost)
        add(groups["by_agent_purpose"][(row.get("agent") or "(none)", purpose)], row, cost)
        add(groups["by_paper"][(paper,)], row, cost)
        add(groups["by_paper_purpose"][(paper, purpose)], row, cost)
        add(embed if is_embedding_row(row, embed_model) else chat, row, cost)
        add(total, row, cost)
    groups.update(chat=chat, embed=embed, total=total, unpriced=dict(unpriced))
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", nargs="?", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir or latest_run(PROJECT_ROOT / "runs")
    rows = load_rows(run_dir)
    print(f"Run: {run_dir.name}  rows: {len(rows)}")

    s = summarize(rows, load_prices(), embedding_deployment(run_dir))
    print_table("Totals by model", ("model",), s["by_model"])
    print_table("Totals by agent and purpose", ("agent", "purpose"), s["by_agent_purpose"])
    print_table("Totals per paper", ("paper_id",), s["by_paper"])
    print_table("Totals per paper and purpose", ("paper_id", "purpose"), s["by_paper_purpose"])

    chat, embed, total = s["chat"], s["embed"], s["total"]
    rate = chat["cached"] / chat["prompt"] if chat["prompt"] else 0.0
    print(f"\nChat prompt tokens: {chat['prompt']}  cached: {chat['cached']}  cache hit rate: {rate:.1%}")
    print(f"Chat completion tokens: {chat['completion']}  of which reasoning: {chat['reasoning']}")
    print(f"Embedding tokens: {embed['prompt']}")
    print(
        f"Cost USD: chat {chat['cost_usd']:.4f}  embeddings {embed['cost_usd']:.4f}  "
        f"total {total['cost_usd']:.4f}"
    )
    print(
        f"Response cache hits: {total['hits']}  saved USD: {total['saved_usd']:.4f}"
    )
    if s["unpriced"]:
        listed = ", ".join(f"{m} ({n} rows)" for m, n in sorted(s["unpriced"].items()))
        print(f"No price in config/prices.json, cost not included: {listed}")


if __name__ == "__main__":
    main()
