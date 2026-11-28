"""Run the Gap Finder once over the whole graph.

Usage:
    python scripts/run_gaps.py [--max-usd 1.00]

With the default RC_GAP_FINDER_MODE=on_demand, uploads no longer run the Gap
Finder; this script (or POST /gaps/run on a running app) does. It uses every
claim in Neo4j whose kind is in RC_COMPARE_KINDS, writes the OpenQuestion
nodes it finds and prints the counts and run totals.

Makes live Azure OpenAI and OpenAlex calls and writes to Neo4j when run.
Loads ``.env`` like the app and passes ``--max-usd`` into RC_MAX_RUN_USD.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import dev_common  # noqa: E402
from src.agents.base_agent import BudgetExceededError  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.ledger import get_ledger  # noqa: E402
from src.core.log_format import configure_logging  # noqa: E402


async def run(cartographer: Any) -> dict[str, int]:
    """Run ``cartographer.find_gaps()`` once and print the counts."""
    result = await cartographer.find_gaps()
    print(f"claims used: {result['claims']}  questions written: {result['questions']}")
    return result


async def _main() -> int:
    from src.agents.cartographer import CartographerAgent
    from src.graph.delta_emitter import DeltaEmitter
    from src.graph.graph_manager import GraphManager

    graph = GraphManager.from_env()
    await graph.initialize()
    cartographer = CartographerAgent(graph_manager=graph, delta_emitter=DeltaEmitter())
    ledger = get_ledger()
    try:
        await run(cartographer)
    except BudgetExceededError as exc:
        print(f"Stopped: {exc}. Questions already written stay in the graph.")
        return dev_common.BUDGET_EXIT_CODE
    finally:
        await cartographer.close()
        await graph.close()
        print(dev_common.format_totals(dev_common.totals(dev_common.ledger_rows(ledger))))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-usd", type=float, default=1.00)
    args = parser.parse_args()
    configure_logging()

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    os.environ["RC_MAX_RUN_USD"] = str(args.max_usd)
    if not os.environ.get("RC_RUN_LABEL"):
        os.environ["RC_RUN_LABEL"] = "gaps"
    get_settings.cache_clear()
    get_ledger.cache_clear()
    return asyncio.run(_main())


if __name__ == "__main__":
    sys.exit(main())
