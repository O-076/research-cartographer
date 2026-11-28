"""Summarize a run's usage ledger.

Usage:
    python scripts/usage_report.py              # latest run under runs/
    python scripts/usage_report.py runs/<run_id>

Prints totals by agent, purpose and model, totals per paper, totals per paper
and purpose (for example compare_pairs and extract_claims calls per paper),
reasoning tokens as a separate column and the prompt cache hit rate. An estimated cost is
printed only when RC_PRICE_INPUT_PER_M, RC_PRICE_OUTPUT_PER_M and
RC_PRICE_EMBED_PER_M are all set (prices in any currency per million tokens).
Cached prompt tokens are priced at the input rate; no discount is assumed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRICE_VARS = ("RC_PRICE_INPUT_PER_M", "RC_PRICE_OUTPUT_PER_M", "RC_PRICE_EMBED_PER_M")
COUNTERS = ("calls", "failed", "prompt", "completion", "reasoning", "cached")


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


def add(totals: dict, row: dict) -> None:
    totals["calls"] += 1
    if row.get("status") != "ok":
        totals["failed"] += 1
    totals["prompt"] += row.get("prompt_tokens") or 0
    totals["completion"] += row.get("completion_tokens") or 0
    totals["reasoning"] += row.get("reasoning_tokens") or 0
    totals["cached"] += row.get("cached_tokens") or 0


def print_table(title: str, key_names: tuple[str, ...], groups: dict) -> None:
    print(f"\n{title}")
    header = [*key_names, *COUNTERS]
    rows = [[*map(str, key), *(str(t[c]) for c in COUNTERS)] for key, t in sorted(groups.items())]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for r in rows:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))


def prices() -> tuple[float, float, float] | None:
    values = [os.environ.get(name) for name in PRICE_VARS]
    if not all(values):
        return None
    return tuple(float(v) for v in values)  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", nargs="?", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir or latest_run(PROJECT_ROOT / "runs")
    rows = load_rows(run_dir)
    embed_model = embedding_deployment(run_dir)
    print(f"Run: {run_dir.name}  rows: {len(rows)}")

    def new() -> dict:
        return dict.fromkeys(COUNTERS, 0)

    by_apm: dict = defaultdict(new)
    by_paper: dict = defaultdict(new)
    by_paper_purpose: dict = defaultdict(new)
    chat, embed = new(), new()
    for row in rows:
        paper = row.get("paper_id") or "(none)"
        add(by_apm[(row.get("agent"), row.get("purpose"), row.get("model"))], row)
        add(by_paper[(paper,)], row)
        add(by_paper_purpose[(paper, row.get("purpose") or "(none)")], row)
        add(embed if is_embedding_row(row, embed_model) else chat, row)

    print_table("Totals by agent, purpose and model", ("agent", "purpose", "model"), by_apm)
    print_table("Totals per paper", ("paper_id",), by_paper)
    print_table("Totals per paper and purpose", ("paper_id", "purpose"), by_paper_purpose)

    rate = chat["cached"] / chat["prompt"] if chat["prompt"] else 0.0
    print(f"\nChat prompt tokens: {chat['prompt']}  cached: {chat['cached']}  cache hit rate: {rate:.1%}")
    print(f"Chat completion tokens: {chat['completion']}  of which reasoning: {chat['reasoning']}")
    print(f"Embedding tokens: {embed['prompt']}")

    price = prices()
    if price is None:
        print("\nCost: not estimated (set " + ", ".join(PRICE_VARS) + ")")
        return
    p_in, p_out, p_embed = price
    cost_in = chat["prompt"] * p_in / 1e6
    cost_out = chat["completion"] * p_out / 1e6
    cost_embed = embed["prompt"] * p_embed / 1e6
    print(
        f"\nEstimated cost: input {cost_in:.4f}  output {cost_out:.4f}  "
        f"embeddings {cost_embed:.4f}  total {cost_in + cost_out + cost_embed:.4f}"
    )


if __name__ == "__main__":
    main()
