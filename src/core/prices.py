"""Per-deployment token prices from ``config/prices.json``.

Prices are USD per 1M tokens, keyed by Azure deployment name (the ``model``
field of a ledger row). Each entry has ``input`` and optionally
``cached_input`` and ``output``.

Cost of one row::

    (prompt - cached) * input + cached * cached_input + completion * output

Azure reports reasoning tokens inside ``completion_tokens``, so they are
billed at the output rate exactly once. A missing ``cached_input`` rate falls
back to ``input``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRICES_PATH = PROJECT_ROOT / "config" / "prices.json"

Prices = dict[str, dict[str, Any]]


def load_prices(path: Path | None = None) -> Prices:
    """Return the ``deployments`` map of the prices file, or {} when absent."""
    path = path or PRICES_PATH
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("Prices file not found: %s", path)
        return {}
    return dict(data.get("deployments") or {})


def _tokens(row: dict[str, Any], key: str) -> int:
    value = row.get(key)
    return int(value) if isinstance(value, (int, float)) else 0


def row_cost(row: dict[str, Any], prices: Prices) -> float | None:
    """Return the USD cost of one ledger row, or None when the deployment is unpriced."""
    price = prices.get(row.get("model") or "")
    if price is None:
        return None
    rate_in = float(price.get("input") or 0.0)
    rate_cached = price.get("cached_input")
    rate_cached = rate_in if rate_cached is None else float(rate_cached)
    rate_out = float(price.get("output") or 0.0)

    prompt = _tokens(row, "prompt_tokens")
    cached = min(_tokens(row, "cached_tokens"), prompt)
    completion = _tokens(row, "completion_tokens") or _tokens(row, "reasoning_tokens")
    cost = (prompt - cached) * rate_in + cached * rate_cached + completion * rate_out
    return cost / 1_000_000
