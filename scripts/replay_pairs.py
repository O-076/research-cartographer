"""Replay compared pairs through the real Comparator path under the current environment.

Usage:
    python scripts/replay_pairs.py --pairs <compared_pairs.jsonl or key_<file>.csv>
                                   --label <name> [--max-usd 1.00] [--export <export dir>]

Feeds the pairs through ``score_dev.predict``, which runs
``ComparatorAgent.compare_pairs``: batching by paper pair, prompt, parser,
strength filter and contradiction check, all read from the current settings.
An ablation is therefore an environment change, for example
RC_REASONING_EFFORT_COMPARATOR=none, RC_MODEL_COMPARATOR=gpt-5.4-nano or
RC_CONTRADICTION_CHECK_ENABLED=false.

``--pairs`` is a compared_pairs.jsonl (from a run folder or an export) or a
pair key file from sample_eval.py (edges, rejected, cut or dropped). A key
file is resolved against the export folder named in the sample_manifest.json
next to it, or ``--export``: compared pairs keep their A and B order, texts,
titles, kinds and cosine; cut pairs take texts and titles from claims.csv.

Pairs are sent sorted by paper pair, original batch and line, cut pairs last
by cosine. With the full compared_pairs.jsonl of a run and an unchanged
RC_COMPARATOR_PAIRS_PER_CALL the replay sends the same batches as the run.

Writes ``runs/<run_id>/replay_<label>.jsonl`` with the fields of
compared_pairs.jsonl and the original claim ids, paper ids, kinds and
cosine, and prints outcome counts and cost. The Comparator's own
compared_pairs.jsonl and dropped_contradictions.jsonl in the same folder use
replay item ids (``<item>:a``). Makes live Azure OpenAI calls when run; the
response cache is on; never touches Neo4j.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import dev_common, score_dev  # noqa: E402
from scripts.sample_eval import dedupe_pairs  # noqa: E402
from src.agents.base_agent import BudgetExceededError  # noqa: E402
from src.agents.comparator import (  # noqa: E402
    CANDIDATES_CUT_FILE,
    COMPARED_PAIRS_FILE,
    UNTITLED,
)
from src.core.config import get_settings  # noqa: E402
from src.core.log_format import configure_logging  # noqa: E402
from src.eval import files  # noqa: E402
from src.eval.export import EDGE_TYPES, pair_key  # noqa: E402

LABEL_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
PAIR_PREFIXES = tuple(
    files.SAMPLE_PREFIX[name]
    for name in (files.EDGES_SAMPLE, files.REJECTED_SAMPLE, files.CUT_SAMPLE, files.DROPPED_SAMPLE)
)
# Fields the replay restores from the original pair; the rest come from the
# Comparator's own compared_pairs.jsonl line.
RESTORED = (
    "claim_a_id", "claim_b_id", "paper_a_id", "paper_b_id",
    "claim_a_kind", "claim_b_kind", "cosine",
)
LINE = "_line"
ITEM = "_item"


class ReplayError(Exception):
    """The pairs cannot be replayed as given."""


def replay_name(label: str) -> str:
    return f"replay_{label}.jsonl"


def load_compared(path: Path) -> list[dict[str, Any]]:
    """compared_pairs.jsonl rows, first row per unordered pair, with their line number."""
    rows = [{**row, LINE: n} for n, row in enumerate(files.read_jsonl(path))]
    return dedupe_pairs(rows)[0]


def resolve_export(key_path: Path, export_dir: Path | None) -> Path:
    """The export folder for a key file: ``--export``, else its sample_manifest.json."""
    if export_dir is not None:
        return export_dir
    manifest = key_path.parent / files.SAMPLE_MANIFEST
    if manifest.is_file():
        recorded = json.loads(manifest.read_text(encoding="utf-8")).get("export_dir")
        if recorded:
            return Path(recorded)
    raise ReplayError(f"no export folder: pass --export or keep {files.SAMPLE_MANIFEST} beside the key")


def load_key_pairs(key_path: Path, export_dir: Path) -> list[dict[str, Any]]:
    """Original pair rows for the items of a pair key file."""
    keys = files.read_csv(key_path)
    bad = [k["item"] for k in keys if not k["item"].startswith(PAIR_PREFIXES)]
    if bad:
        raise ReplayError("not pair items (claims cannot be replayed): " + ", ".join(bad))
    compared = {
        pair_key(r["claim_a_id"], r["claim_b_id"]): r
        for r in load_compared(export_dir / COMPARED_PAIRS_FILE)
    }
    cut = {
        pair_key(r["claim_a_id"], r["claim_b_id"]): r
        for r in files.read_jsonl(export_dir / CANDIDATES_CUT_FILE)
    }
    claims = {c["id"]: c for c in files.read_csv(export_dir / files.CLAIMS_CSV)}
    rows, missing = [], []
    for key in keys:
        pair = pair_key(key["claim_a_id"], key["claim_b_id"])
        if pair in compared:
            rows.append({**compared[pair], ITEM: key["item"]})
            continue
        source = cut.get(pair)
        a = claims.get(source["claim_a_id"]) if source else None
        b = claims.get(source["claim_b_id"]) if source else None
        if a is None or b is None:
            missing.append(key["item"])
            continue
        rows.append({
            "batch": None, "claim_a_id": a["id"], "claim_b_id": b["id"],
            "paper_a_id": a["paper_id"], "paper_b_id": b["paper_id"],
            "paper_a_title": a["paper_title"] or UNTITLED,
            "paper_b_title": b["paper_title"] or UNTITLED,
            "claim_a_text": a["text"], "claim_b_text": b["text"],
            "claim_a_kind": a["kind"], "claim_b_kind": b["kind"],
            "cosine": source.get("cosine"), ITEM: key["item"],
        })
    if missing:
        raise ReplayError("pairs not found in the export: " + ", ".join(missing))
    return rows


def order_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compared pairs by (paper pair, batch, line), then cut pairs by cosine descending."""
    def order(row: dict[str, Any]) -> tuple:
        if row.get("batch") is None:
            cosine = float(row["cosine"]) if row.get("cosine") is not None else 0.0
            return (1, "", "", 0, -cosine, row["claim_a_id"], row["claim_b_id"])
        return (0, row["paper_a_id"], row["paper_b_id"], int(row["batch"]),
                row.get(LINE, 0), "", "")
    return sorted(rows, key=order)


def to_items(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Original rows by item name, in send order (key items, else P00001, P00002, ...)."""
    width = max(5, len(str(len(rows))))
    return {row.get(ITEM) or f"P{n:0{width}d}": row for n, row in enumerate(rows, 1)}


def score_dev_items(by_item: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Items in the shape ``score_dev.build_pairs`` reads, keeping the real paper ids."""
    return [
        {
            "item": item,
            **{
                f"claim_{side}": {
                    "paper": row[f"paper_{side}_title"] or UNTITLED,
                    "paper_id": row[f"paper_{side}_id"],
                    "text": row[f"claim_{side}_text"],
                }
                for side in ("a", "b")
            },
        }
        for item, row in by_item.items()
    ]


def map_back(
    logged: list[dict[str, Any]], by_item: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Comparator lines with the original ids, kinds and cosine; plus items never logged."""
    out, seen = [], set()
    for line in logged:
        item = line["claim_a_id"].rsplit(":", 1)[0]
        original = by_item[item]
        seen.add(item)
        out.append({k: original.get(k) if k in RESTORED else v for k, v in line.items()})
    return out, [item for item in by_item if item not in seen]


async def replay(
    agent: Any, rows: list[dict[str, Any]], ledger: Any, label: str
) -> tuple[list[dict[str, Any]], list[str], BudgetExceededError | None]:
    """Run the pairs, write replay_<label>.jsonl; return its rows, unlogged items, budget stop."""
    logged_path = ledger.run_dir / COMPARED_PAIRS_FILE
    if logged_path.exists():
        raise ReplayError(f"{logged_path} already exists; use a new run folder (RC_RUN_LABEL)")
    by_item = to_items(order_rows(rows))
    items = score_dev_items(by_item)
    stopped: BudgetExceededError | None = None
    predictions: dict[str, Any] = {}
    try:
        predictions = await score_dev.predict(agent, items, [])
    except BudgetExceededError as exc:
        stopped = exc
    logged = files.read_jsonl(logged_path)
    replayed, unlogged = map_back(logged, by_item)
    files.write_jsonl(ledger.run_dir / replay_name(label), replayed)
    if predictions:
        logged_edges = {
            line["claim_a_id"].rsplit(":", 1)[0] for line in logged if line["outcome"] in EDGE_TYPES
        }
        predicted = {i for i, p in predictions.items() if p.relation != score_dev.NONE}
        if logged_edges != predicted:
            print(f"Warning: {len(logged_edges ^ predicted)} pairs differ between edges and the log")
    return replayed, unlogged, stopped


def settings_line() -> str:
    s = get_settings()
    return (
        f"comparator deployment {s.deployment_for('comparator')}  "
        f"reasoning effort {s.effort_for('comparator')}  "
        f"contradiction check {s.contradiction_check_enabled}  "
        f"min strength {s.comparator_min_edge_strength}  "
        f"pairs per call {s.comparator_pairs_per_call}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--label", required=True, help="letters, digits, dot, dash, underscore")
    parser.add_argument("--max-usd", type=float, default=1.00)
    parser.add_argument("--export", type=Path, help="export folder for a key file")
    args = parser.parse_args()
    configure_logging()
    if not LABEL_PATTERN.match(args.label):
        print(f"Bad --label {args.label!r}: use letters, digits, '.', '-' or '_'")
        return 2
    try:
        if args.pairs.suffix == ".jsonl":
            rows = load_compared(args.pairs)
        else:
            rows = load_key_pairs(args.pairs, resolve_export(args.pairs, args.export))
    except (ReplayError, FileNotFoundError) as exc:
        print(f"Cannot replay: {exc}")
        return 2
    if not rows:
        print(f"No pairs in {args.pairs}")
        return 2

    dev_common.prepare_env(args.max_usd, f"replay-{args.label}")
    from src.agents.comparator import ComparatorAgent
    from src.core.ledger import get_ledger

    ledger = get_ledger()
    print(settings_line())
    agent = ComparatorAgent()

    async def go() -> tuple[list[dict[str, Any]], list[str], BudgetExceededError | None]:
        try:
            return await replay(agent, rows, ledger, args.label)
        finally:
            await agent.close()

    try:
        replayed, unlogged, stopped = asyncio.run(go())
    except ReplayError as exc:
        print(f"Cannot replay: {exc}")
        return 2
    for outcome, count in sorted(Counter(r["outcome"] for r in replayed).items()):
        print(f"{outcome}: {count}")
    print(dev_common.format_totals(dev_common.totals(dev_common.ledger_rows(ledger))))
    print(f"Wrote {ledger.run_dir / replay_name(args.label)} ({len(replayed)} of {len(rows)} pairs)")
    if stopped is not None:
        print(f"Stopped: {stopped}. Unsent pairs are logged as budget_skipped.")
        return dev_common.BUDGET_EXIT_CODE
    if unlogged:
        print("Pairs missing from the Comparator log: " + ", ".join(unlogged))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
