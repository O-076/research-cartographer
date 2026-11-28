"""Shared setup and ledger summaries for the dev scripts.

The dev scripts load settings the same way the app does (``.env`` through
python-dotenv, then ``get_settings()``), turn the response cache on for their
own process, pass ``--max-usd`` into the spend cap and write their ledger
under ``runs/<run_id>/``. They never construct a GraphManager.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import get_settings  # noqa: E402
from src.core.ledger import UsageLedger, get_ledger  # noqa: E402

CACHE_HIT = "cache_hit"
BUDGET_EXIT_CODE = 3


def prepare_env(max_usd: float, label: str) -> None:
    """Load .env like the app, enable the cache and set the spend cap for this process."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    os.environ["RC_LLM_CACHE"] = "true"
    os.environ["RC_MAX_RUN_USD"] = str(max_usd)
    if not os.environ.get("RC_RUN_LABEL"):
        os.environ["RC_RUN_LABEL"] = label
    get_settings.cache_clear()
    get_ledger.cache_clear()


def ledger_rows(ledger: UsageLedger) -> list[dict[str, Any]]:
    """Return every row this run has written so far."""
    if not ledger.usage_path.is_file():
        return []
    with ledger.usage_path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calls sent, cache hits, failures, tokens of sent calls and cost."""
    out: dict[str, Any] = {
        "calls": 0,
        "cache_hits": 0,
        "failed": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
        "unpriced_rows": 0,
    }
    for row in rows:
        if row.get("status") == CACHE_HIT:
            out["cache_hits"] += 1
            continue
        out["calls"] += 1
        if row.get("status") != "ok":
            out["failed"] += 1
        for key in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
            out[key] += row.get(key) or 0
        if row.get("cost_usd") is None:
            out["unpriced_rows"] += 1
        else:
            out["cost_usd"] += row["cost_usd"]
    out["cost_usd"] = round(out["cost_usd"], 6)
    return out


def totals_by_paper(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("paper_id") or "(none)"].append(row)
    return {paper: totals(group) for paper, group in grouped.items()}


COMPARE_PURPOSE = "compare_pairs"
MIN_COST_ROWS = 5


def compare_cost_basis(runs_dir: Path, min_rows: int = MIN_COST_ROWS) -> dict[str, Any] | None:
    """Mean cost of one Comparator call, from the newest ledger with enough rows.

    Looks at ``runs/<run_id>/usage.jsonl`` from the newest run id down and
    takes the first ledger with at least ``min_rows`` rows of purpose
    compare_pairs whose status is not cache_hit and whose cost_usd is set.
    Returns the ledger path, the row count and the mean, or None.
    """
    if not runs_dir.is_dir():
        return None
    for run_dir in sorted((p for p in runs_dir.iterdir() if p.is_dir()), reverse=True):
        usage = run_dir / "usage.jsonl"
        if not usage.is_file():
            continue
        costs: list[float] = []
        with usage.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if (
                    row.get("purpose") == COMPARE_PURPOSE
                    and row.get("status") != CACHE_HIT
                    and row.get("cost_usd") is not None
                ):
                    costs.append(float(row["cost_usd"]))
        if len(costs) >= min_rows:
            return {"ledger": str(usage), "rows": len(costs), "mean_usd": sum(costs) / len(costs)}
    return None


def format_totals(t: dict[str, Any]) -> str:
    return (
        f"calls {t['calls']}  cache hits {t['cache_hits']}  failed {t['failed']}  "
        f"tokens prompt {t['prompt_tokens']} (cached {t['cached_tokens']}) "
        f"completion {t['completion_tokens']} (reasoning {t['reasoning_tokens']})  "
        f"cost USD {t['cost_usd']:.4f}"
        + (f"  unpriced rows {t['unpriced_rows']}" if t["unpriced_rows"] else "")
    )
