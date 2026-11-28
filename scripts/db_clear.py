"""Delete every node and relationship in the configured Neo4j database.

Usage:
    python scripts/db_clear.py

Reads NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD and NEO4J_DATABASE from the
environment (loading the project .env first, as the app does). Prints the
target host, database and current node count, then asks you to type the host
name. Anything else aborts without deleting. The Cypher lives in
GraphManager.clear_all().
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def target_host(uri: str) -> str:
    """Return the host part of a Neo4j URI, or the URI itself if it has none."""
    return urlsplit(uri).hostname or uri


def is_confirmed(host: str, answer: str) -> bool:
    """The user must type the exact host name to proceed."""
    return bool(host) and answer.strip() == host


async def _clear(input_fn: Callable[[str], str]) -> int:
    from src.core.config import get_settings
    from src.graph.graph_manager import GraphManager

    uri = os.getenv("NEO4J_URI", "")
    if not uri:
        print("NEO4J_URI is not set; nothing to clear.")
        return 2
    host = target_host(uri)
    database = get_settings().neo4j_database or "(driver default)"

    graph = GraphManager.from_env()
    try:
        count = await graph.count_nodes()
        print(f"Target host:     {host}")
        print(f"Target database: {database}")
        print(f"Nodes present:   {count}")
        answer = input_fn("Type the host name to delete everything, anything else aborts: ")
        if not is_confirmed(host, answer):
            print("Aborted. Nothing was deleted.")
            return 1
        result = await graph.clear_all()
        print(
            f"Deleted {result['nodes_deleted']} nodes and "
            f"{result['relationships_deleted']} relationships."
        )
        return 0
    finally:
        await graph.close()


def main(input_fn: Callable[[str], str] = input) -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    return asyncio.run(_clear(input_fn))


if __name__ == "__main__":
    sys.exit(main())
