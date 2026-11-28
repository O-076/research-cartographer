"""Score the Comparator against a development edge set.

Usage:
    python scripts/score_dev.py edges [--set eval/dev/edges_dev_v1.json] [--max-usd 1.00]

Feeds every pair of the set through the real Comparator code path
(``ComparatorAgent.compare_pairs``: prompt builder, batching by paper pair,
parser, strength filter and contradiction check). Makes live Azure OpenAI
calls when run; the response cache is on, so a rerun with unchanged prompts
costs nothing. Never touches Neo4j.

Writes ``runs/<run_id>/dev_edges.csv`` and ``dev_edges_summary.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import dev_common  # noqa: E402
from src.agents.base_agent import BudgetExceededError  # noqa: E402
from src.graph.schema import Claim  # noqa: E402

DEFAULT_SET = PROJECT_ROOT / "eval" / "dev" / "edges_dev_v1.json"
NONE = "NONE"
GOLD_DIRECTION = {"a_to_b": "ab", "b_to_a": "ba"}
WEIGHTED_LABEL = "estimated precision on the baseline's accepted pairs"
CSV_FIELDS = ("item", "stratum", "gold", "prediction", "direction", "strength", "reason")


@dataclass(frozen=True, slots=True)
class Prediction:
    relation: str  # upper case, NONE when no edge was kept
    direction: str = ""
    strength: float | None = None
    reason: str = ""


def load_set(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stratum_weights(sampling: dict[str, Any]) -> dict[str, float]:
    """Weight per stratum: stratum_totals[s] / plan[s]."""
    plan, totals = sampling["plan"], sampling["stratum_totals"]
    return {s: totals[s] / plan[s] for s in plan if plan[s]}


def _paper_id(title: str) -> str:
    return "dev-" + hashlib.sha256(title.encode("utf-8")).hexdigest()[:10]


def build_pairs(
    items: list[dict[str, Any]],
) -> tuple[list[tuple[Claim, Claim]], dict[str, str]]:
    """Return (claim A, claim B) pairs and paper titles.

    Claim ids are ``<item>:a`` and ``<item>:b``; they stay in code and are
    never sent to the model. Paper ids are derived from titles.
    """
    pairs: list[tuple[Claim, Claim]] = []
    titles: dict[str, str] = {}
    for item in items:
        claims = []
        for side in ("a", "b"):
            source = item[f"claim_{side}"]
            paper_id = _paper_id(source["paper"])
            titles[paper_id] = source["paper"]
            claims.append(
                Claim(
                    id=f"{item['item']}:{side}",
                    paper_id=paper_id,
                    text=source["text"],
                    type=source.get("type") or "finding",
                    section=source.get("section") or "unknown",
                )
            )
        pairs.append((claims[0], claims[1]))
    return pairs, titles


async def predict(agent, items: list[dict[str, Any]]) -> dict[str, Prediction]:
    """Run the Comparator on every pair; items without a kept edge are NONE."""
    pairs, titles = build_pairs(items)
    found: dict[str, Prediction] = {}
    async for edge in agent.compare_pairs(pairs, titles):
        item, side = edge.source_claim_id.rsplit(":", 1)
        prediction = Prediction(
            relation=edge.type.upper(),
            direction="ab" if side == "a" else "ba",
            strength=edge.strength,
            reason=edge.reasoning,
        )
        current = found.get(item)
        if current is None or (prediction.strength or 0) > (current.strength or 0):
            found[item] = prediction
    return {item["item"]: found.get(item["item"], Prediction(NONE)) for item in items}


def _is_gold_none(item: dict[str, Any]) -> bool:
    return item["gold_relations"] == [NONE]


def score(
    items: list[dict[str, Any]],
    predictions: dict[str, Prediction],
    weights: dict[str, float],
) -> dict[str, Any]:
    """Compute the dev metrics.

    - false edges: predictions other than NONE on gold-NONE pairs
    - real relations kept: predictions in gold_relations on the other pairs,
      and how many of those also match gold_direction where it is set
    - precision among kept pairs (prediction other than NONE)
    - weighted precision among kept pairs, each pair weighted by
      stratum_totals[stratum] / plan[stratum]
    """
    gold_none = [i for i in items if _is_gold_none(i)]
    gold_real = [i for i in items if not _is_gold_none(i)]
    pred = {i["item"]: predictions[i["item"]] for i in items}

    false_edges = sum(1 for i in gold_none if pred[i["item"]].relation != NONE)
    real_kept = [i for i in gold_real if pred[i["item"]].relation in i["gold_relations"]]
    with_direction = [i for i in real_kept if i.get("gold_direction")]
    direction_ok = sum(
        1
        for i in with_direction
        if pred[i["item"]].direction == GOLD_DIRECTION.get(i["gold_direction"])
    )

    kept = [i for i in items if pred[i["item"]].relation != NONE]
    correct = [pred[i["item"]].relation in i["gold_relations"] for i in kept]
    precision = sum(correct) / len(kept) if kept else None
    w = [weights[i["stratum"]] for i in kept]
    weighted = (
        sum(wi for wi, ok in zip(w, correct) if ok) / sum(w) if kept and sum(w) else None
    )
    return {
        "pairs": len(items),
        "false_edges": false_edges,
        "gold_none": len(gold_none),
        "real_relations_kept": len(real_kept),
        "gold_real": len(gold_real),
        "real_kept_with_gold_direction": len(with_direction),
        "real_kept_direction_correct": direction_ok,
        "gold_real_with_direction": sum(1 for i in gold_real if i.get("gold_direction")),
        "kept": len(kept),
        "precision_kept": precision,
        "weighted_precision_kept": weighted,
        "weighted_precision_label": WEIGHTED_LABEL,
        "stratum_weights": weights,
    }


def table(items: list[dict[str, Any]], predictions: dict[str, Prediction]) -> list[dict[str, Any]]:
    rows = []
    for i in items:
        p = predictions[i["item"]]
        rows.append(
            {
                "item": i["item"],
                "stratum": i["stratum"],
                "gold": "|".join(i["gold_relations"]),
                "prediction": p.relation,
                "direction": p.direction,
                "strength": "" if p.strength is None else round(p.strength, 3),
                "reason": p.reason,
            }
        )
    return rows


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def report(metrics: dict[str, Any], usage: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    m = metrics
    lines = [
        f"false edges: {m['false_edges']} of {m['gold_none']} gold NONE pairs",
        f"real relations kept: {m['real_relations_kept']} of {m['gold_real']}; "
        f"gold direction matched: {m['real_kept_direction_correct']} of "
        f"{m['real_kept_with_gold_direction']} kept pairs with a gold direction",
        f"precision among kept pairs: {_fmt(m['precision_kept'])} ({m['kept']} kept)",
        f"{WEIGHTED_LABEL}: {_fmt(m['weighted_precision_kept'])}",
        dev_common.format_totals(usage),
        "",
        "\t".join(CSV_FIELDS),
    ]
    lines += ["\t".join(str(r[f]) for f in CSV_FIELDS) for r in rows]
    return "\n".join(lines)


async def run_edges(set_path: Path, agent, ledger, out_dir: Path) -> dict[str, Any]:
    """Predict, score, write the CSV and summary JSON, return the summary."""
    data = load_set(set_path)
    items = data["pairs"]
    predictions = await predict(agent, items)
    metrics = score(items, predictions, stratum_weights(data["sampling"]))
    rows = table(items, predictions)
    usage = dev_common.totals(dev_common.ledger_rows(ledger))

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "dev_edges.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "set": str(set_path),
        "set_name": data.get("name"),
        "run_id": ledger.run_id,
        "deployment": getattr(agent, "_openai_deployment", None),
        "metrics": metrics,
        "usage": usage,
        "comparator": dict(agent.last_stats),
    }
    (out_dir / "dev_edges_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(report(metrics, usage, rows))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    edges = sub.add_parser("edges", help="score the Comparator on a dev edge set")
    edges.add_argument("--set", type=Path, default=DEFAULT_SET)
    edges.add_argument("--max-usd", type=float, default=1.00)
    args = parser.parse_args()

    dev_common.prepare_env(args.max_usd, "dev-edges")
    from src.agents.comparator import ComparatorAgent
    from src.core.ledger import get_ledger

    ledger = get_ledger()
    agent = ComparatorAgent()

    async def go() -> None:
        try:
            await run_edges(args.set, agent, ledger, ledger.run_dir)
        finally:
            await agent.close()

    try:
        asyncio.run(go())
    except BudgetExceededError as exc:
        usage = dev_common.totals(dev_common.ledger_rows(ledger))
        print(f"Stopped: {exc}. No metrics written.\n{dev_common.format_totals(usage)}")
        return dev_common.BUDGET_EXIT_CODE
    print(f"\nWrote {ledger.run_dir / 'dev_edges.csv'} and dev_edges_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
