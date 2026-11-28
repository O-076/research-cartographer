"""Score the Comparator and the claim kind classifier against development sets.

Usage:
    python scripts/score_dev.py edges [--set eval/dev/edges_dev_v1.json] [--max-usd 1.00]
                                      [--kind-filter]
    python scripts/score_dev.py claims [--set eval/dev/claims_dev_v1.json] [--max-usd 1.00]

Feeds every pair of the set through the real Comparator code path
(``ComparatorAgent.compare_pairs``: prompt builder, batching by paper pair,
parser, strength filter and contradiction check). Makes live Azure OpenAI
calls when run; the response cache is on, so a rerun with unchanged prompts
costs nothing. Never touches Neo4j.

Writes ``runs/<run_id>/dev_edges.csv`` (with the stage each pair was dropped
at), ``dev_edges_summary.json``, ``dev_edges_trace.jsonl`` (every stage per
pair) and ``rejected_rows.jsonl`` (reply rows that match no pair, and repeat
rows for a pair, exactly as returned).

``edges --kind-filter`` also classifies every distinct claim of the pairs
with the real claim kind classifier and reports the metrics twice: on all
pairs, and on only the pairs whose two claims both have a kind in
``compare_kinds``. The Comparator still runs on every pair exactly as without
the flag, so its calls are served from the cache. Writes
``dev_edges_kinds.csv``.

``claims`` classifies every claim of the claim set (except gold_kind
not_supported) through ``ClaimClassifierAgent.classify`` and prints the 4 by
4 confusion matrix plus the shares kept and excluded by ``compare_kinds``.
The claim set has no quotes, so each claim's text is sent in the quote's
place. Writes ``dev_claims.csv`` and ``dev_claims_summary.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import dev_common  # noqa: E402
from src.agents.base_agent import BudgetExceededError  # noqa: E402
from src.agents.comparator import BAD_PAIR as BAD_PAIR_NUMBER  # noqa: E402
from src.agents.comparator import DUPLICATE as DUPLICATE_ROW  # noqa: E402
from src.core.config import CLAIM_KINDS, get_settings  # noqa: E402
from src.core.log_format import configure_logging  # noqa: E402
from src.graph.schema import Claim  # noqa: E402

DEFAULT_SET = PROJECT_ROOT / "eval" / "dev" / "edges_dev_v1.json"
DEFAULT_CLAIMS_SET = PROJECT_ROOT / "eval" / "dev" / "claims_dev_v1.json"
NOT_SUPPORTED = "not_supported"
KEEP_KINDS = ("finding", "design_choice")
EXCLUDE_KINDS = ("trivia", "background")
NO_QUOTE_NOTE = (
    "Note: the claim set has no quotes, so each claim's text was sent in the quote's place."
)
CLAIM_CSV_FIELDS = ("item", "paper", "gold_kind", "predicted_kind", "compared")
NONE = "NONE"
GOLD_DIRECTION = {"a_to_b": "ab", "b_to_a": "ba"}
WEIGHTED_LABEL = "estimated precision on the baseline's accepted pairs"
CSV_FIELDS = (
    "item", "stratum", "gold", "prediction", "direction", "strength", "reason",
    "raw_relation", "raw_direction", "raw_strength", "dropped_at", "drop_reason",
)
# dropped_at values; an empty value means the edge was kept.
OMITTED = "omitted"
MODEL_NONE = "model_none"
VALIDATION = "validation"
STRENGTH_FILTER = "strength_filter"
CONTRADICTION_CHECK = "contradiction_check"
BATCH_FAILED = "batch_failed"
NOT_SENT = "not_sent"
KEPT_LABEL = "kept"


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


async def predict(
    agent, items: list[dict[str, Any]], events: list[dict[str, Any]] | None = None
) -> dict[str, Prediction]:
    """Run the Comparator on every pair; items without a kept edge are NONE.

    When ``events`` is a list, the Comparator's stage events are appended to it.
    """
    pairs, titles = build_pairs(items)
    found: dict[str, Prediction] = {}
    trace = events.append if events is not None else None
    async for edge in agent.compare_pairs(pairs, titles, trace=trace):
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


def _raw(value: Any) -> str:
    """A raw reply value as returned: strings as is, anything else as JSON."""
    return value if isinstance(value, str) else json.dumps(value)


def _check_reason(check: dict[str, Any]) -> str:
    if check.get("skipped"):
        return "skipped: spend cap reached"
    if check.get("error"):
        return f"check failed: {check['error']}"
    return (
        f"same_scope={json.dumps(check.get('same_scope'))} "
        f"conflict={json.dumps(check.get('conflict'))}: {check.get('reason', '')}"
    )


def fold_trace(
    items: list[dict[str, Any]], events: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Fold Comparator stage events into one record per item.

    Returns (records by item, rejected rows). A record holds the batch, every
    reply row matched to the pair, the strength and check stages, the raw
    relation, direction and strength of the shown row (the accepted row if
    any, else the first matched row), ``dropped_at`` and ``drop_reason``.
    Rejected rows are reply rows that match no pair, plus repeat rows for a
    pair, each with the batch number and the row exactly as returned.
    """
    by_pair = {(f"{i['item']}:a", f"{i['item']}:b"): i["item"] for i in items}
    records: dict[str, dict[str, Any]] = {
        i["item"]: {"item": i["item"], "batch": None, "batch_status": None, "rows": [],
                    "strength": None, "check": None}
        for i in items
    }
    rejected_rows: list[dict[str, Any]] = []
    for event in events:
        kind, batch = event["event"], event["batch"]
        if kind == "batch":
            for pair in event["pairs"]:
                record = records[by_pair[tuple(pair)]]
                record["batch"], record["batch_status"] = batch, event["status"]
                if event.get("error"):
                    record["batch_error"] = event["error"]
            continue
        pair = event.get("pair")
        if kind == "row" and pair is None and event["status"] == "none":
            continue  # a NONE row is model_none, never a rejected row
        if kind == "row" and pair is None:
            reason = event["reason"] or BAD_PAIR_NUMBER
            rejected_rows.append({"batch": batch, "row": event["row"], "reason": reason})
            continue
        record = records[by_pair[tuple(pair)]]
        if kind == "row":
            row = {"row": event["row"], "status": event["status"], "reason": event["reason"]}
            record["rows"].append(row)
            if event["reason"] == DUPLICATE_ROW:
                rejected_rows.append({
                    "batch": batch, "row": event["row"], "reason": DUPLICATE_ROW,
                    "pair_number": event["row"][0],
                })
        elif kind in ("strength", "check"):
            record[kind] = {k: v for k, v in event.items() if k not in ("event", "batch", "pair")}

    for record in records.values():
        _decide(record)
    return records, rejected_rows


def _decide(record: dict[str, Any]) -> None:
    """Set the raw columns, ``dropped_at`` and ``drop_reason`` of one record."""
    rows = record["rows"]
    accepted = [r for r in rows if r["status"] == "accepted"]
    shown = accepted[0] if accepted else (rows[0] if rows else None)
    raw = shown["row"] if shown else None
    for key, index in (("raw_relation", 1), ("raw_direction", 2), ("raw_strength", 3)):
        # Short NONE rows may lack the later fields.
        has_field = isinstance(raw, list) and len(raw) > index
        record[key] = _raw(raw[index]) if has_field else ""
    strength, check = record["strength"], record["check"]
    if record["batch_status"] is None:
        dropped, reason = NOT_SENT, "batch not sent"
    elif record["batch_status"] != "ok":
        dropped = BATCH_FAILED
        reason = f"{record['batch_status']}: {record.get('batch_error', '')}".rstrip(": ")
    elif shown is None:
        dropped, reason = OMITTED, "pair not listed in the reply"
    elif shown["status"] == "none":
        dropped, reason = MODEL_NONE, "row labelled NONE"
    elif shown["status"] == "rejected":
        dropped, reason = VALIDATION, shown["reason"]
    elif strength is not None and not strength["passed"]:
        dropped = STRENGTH_FILTER
        reason = f"strength {strength['strength']} < threshold {strength['threshold']}"
    elif check is not None and not check["keep"]:
        dropped, reason = CONTRADICTION_CHECK, _check_reason(check)
    else:
        dropped, reason = "", ""
    record["dropped_at"], record["drop_reason"] = dropped, reason


def dropped_counts(records: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Count records per ``dropped_at`` value; kept edges count as "kept"."""
    counts = Counter(r["dropped_at"] or KEPT_LABEL for r in records.values())
    return dict(sorted(counts.items()))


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


def table(
    items: list[dict[str, Any]],
    predictions: dict[str, Prediction],
    records: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for i in items:
        p = predictions[i["item"]]
        record = (records or {}).get(i["item"], {})
        rows.append(
            {
                "item": i["item"],
                "stratum": i["stratum"],
                "gold": "|".join(i["gold_relations"]),
                "prediction": p.relation,
                "direction": p.direction,
                "strength": "" if p.strength is None else round(p.strength, 3),
                "reason": p.reason,
                **{f: record.get(f, "") for f in CSV_FIELDS[7:]},
            }
        )
    return rows


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def metric_lines(metrics: dict[str, Any]) -> list[str]:
    m = metrics
    return [
        f"false edges: {m['false_edges']} of {m['gold_none']} gold NONE pairs",
        f"real relations kept: {m['real_relations_kept']} of {m['gold_real']}; "
        f"gold direction matched: {m['real_kept_direction_correct']} of "
        f"{m['real_kept_with_gold_direction']} kept pairs with a gold direction",
        f"precision among kept pairs: {_fmt(m['precision_kept'])} ({m['kept']} kept)",
        f"{WEIGHTED_LABEL}: {_fmt(m['weighted_precision_kept'])}",
    ]


def report(
    metrics: dict[str, Any],
    usage: dict[str, Any],
    rows: list[dict[str, Any]],
    drops: dict[str, int] | None = None,
) -> str:
    lines = [*metric_lines(metrics), dev_common.format_totals(usage)]
    if drops is not None:
        lines.append("dropped_at: " + "  ".join(f"{k} {v}" for k, v in drops.items()))
    lines += [
        "",
        "\t".join(CSV_FIELDS),
    ]
    lines += ["\t".join(str(r[f]) for f in CSV_FIELDS) for r in rows]
    return "\n".join(lines)


def _claim_key(item: dict[str, Any], side: str) -> str:
    """Identity of a dev claim: its id in the set, else the pair side."""
    return item[f"claim_{side}"].get("id") or f"{item['item']}:{side}"


def distinct_claims(items: list[dict[str, Any]]) -> tuple[list[Claim], dict[str, str]]:
    """Return each distinct claim of the pairs once (id = claim key) and paper titles."""
    pairs, titles = build_pairs(items)
    claims: dict[str, Claim] = {}
    for item, pair in zip(items, pairs):
        for side, claim in zip(("a", "b"), pair):
            key = _claim_key(item, side)
            claims.setdefault(key, Claim(
                id=key, paper_id=claim.paper_id, text=claim.text,
                type=claim.type, section=claim.section,
            ))
    return list(claims.values()), titles


def kind_filter_split(
    items: list[dict[str, Any]], kinds: dict[str, str], compare_kinds: frozenset[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (pairs whose two claims both have a compared kind, the other pairs)."""
    kept, removed = [], []
    for item in items:
        both = all(kinds[_claim_key(item, side)] in compare_kinds for side in ("a", "b"))
        (kept if both else removed).append(item)
    return kept, removed


def kind_filter_report(summary: dict[str, Any]) -> str:
    k = summary
    return "\n".join([
        "",
        f"kind filter (compare_kinds {','.join(k['compare_kinds'])}), "
        f"{k['distinct_claims']} distinct claims classified: {k['claim_kinds']}",
        f"pairs removed by the kind filter: {k['pairs_removed']} of {k['pairs']}; "
        f"gold NONE among them: {k['removed_gold_none']}",
        f"metrics on the {k['pairs'] - k['pairs_removed']} pairs that pass the filter:",
        *(f"  {line}" for line in metric_lines(k["metrics"])),
    ])


async def run_edges(
    set_path: Path, agent, ledger, out_dir: Path, classifier=None
) -> dict[str, Any]:
    """Predict, score, write the CSV and summary JSON, return the summary.

    With ``classifier``, also classify the distinct claims and score the
    pairs that pass the kind filter (see ``kind_filter_split``).
    """
    data = load_set(set_path)
    items = data["pairs"]
    events: list[dict[str, Any]] = []
    predictions = await predict(agent, items, events)
    records, rejected_rows = fold_trace(items, events)
    drops = dropped_counts(records)
    weights = stratum_weights(data["sampling"])
    metrics = score(items, predictions, weights)
    rows = table(items, predictions, records)
    kind_summary: dict[str, Any] | None = None
    if classifier is not None:
        claims, titles = distinct_claims(items)
        kinds = {c.id: c.kind for c in await classifier.classify(claims, titles)}
        compare_kinds = get_settings().compare_kind_set()
        kept, removed = kind_filter_split(items, kinds, compare_kinds)
        kind_summary = {
            "compare_kinds": sorted(compare_kinds),
            "distinct_claims": len(claims),
            "claim_kinds": dict(sorted(Counter(kinds.values()).items())),
            "pairs": len(items),
            "pairs_removed": len(removed),
            "removed_gold_none": sum(1 for i in removed if _is_gold_none(i)),
            "metrics": score(kept, predictions, weights),
            "classifier": dict(classifier.last_stats),
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "dev_edges_kinds.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("item", "kind_a", "kind_b", "compared"))
            kept_items = {i["item"] for i in kept}
            for i in items:
                writer.writerow((i["item"], kinds[_claim_key(i, "a")], kinds[_claim_key(i, "b")],
                                 i["item"] in kept_items))
    usage = dev_common.totals(dev_common.ledger_rows(ledger))

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "dev_edges.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    _write_jsonl(out_dir / "dev_edges_trace.jsonl", records.values())
    _write_jsonl(out_dir / "rejected_rows.jsonl", rejected_rows)
    summary = {
        "set": str(set_path),
        "set_name": data.get("name"),
        "run_id": ledger.run_id,
        "deployment": getattr(agent, "_openai_deployment", None),
        "metrics": metrics,
        "usage": usage,
        "comparator": dict(agent.last_stats),
        "dropped_at": drops,
        "rejected_rows": len(rejected_rows),
    }
    if kind_summary is not None:
        summary["kind_filter"] = kind_summary
    (out_dir / "dev_edges_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(report(metrics, usage, rows, drops))
    if kind_summary is not None:
        print(kind_filter_report(kind_summary))
    return summary


# ---------------------------------------------------------------------------
# Claim kinds
# ---------------------------------------------------------------------------


def build_claims(items: list[dict[str, Any]]) -> tuple[list[Claim], dict[str, str]]:
    """Return one Claim per item (id = item, no quote) and paper titles."""
    claims: list[Claim] = []
    titles: dict[str, str] = {}
    for item in items:
        paper_id = _paper_id(item["paper"])
        titles[paper_id] = item["paper"]
        claims.append(
            Claim(
                id=item["item"],
                paper_id=paper_id,
                text=item["text"],
                type=item.get("type") or "finding",
                section=item.get("section") or "unknown",
            )
        )
    return claims, titles


def _share(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_kinds(
    items: list[dict[str, Any]], predicted: dict[str, str], compare_kinds: frozenset[str]
) -> dict[str, Any]:
    """Confusion matrix (gold rows, predicted columns) and filter shares."""
    matrix = {gold: dict.fromkeys(CLAIM_KINDS, 0) for gold in CLAIM_KINDS}
    for item in items:
        matrix[item["gold_kind"]][predicted[item["item"]]] += 1
    keep = [i for i in items if i["gold_kind"] in KEEP_KINDS]
    drop = [i for i in items if i["gold_kind"] in EXCLUDE_KINDS]
    kept = sum(1 for i in keep if predicted[i["item"]] in compare_kinds)
    excluded = sum(1 for i in drop if predicted[i["item"]] not in compare_kinds)
    return {
        "claims": len(items),
        "compare_kinds": sorted(compare_kinds),
        "confusion": matrix,
        "correct": sum(matrix[k][k] for k in CLAIM_KINDS),
        "gold_keep": len(keep),
        "gold_keep_kept": kept,
        "gold_keep_kept_share": _share(kept, len(keep)),
        "gold_exclude": len(drop),
        "gold_exclude_excluded": excluded,
        "gold_exclude_excluded_share": _share(excluded, len(drop)),
    }


def kinds_report(metrics: dict[str, Any], usage: dict[str, Any], skipped: int) -> str:
    m = metrics
    width = max(len(k) for k in CLAIM_KINDS) + 2
    header = "gold / predicted".ljust(width + 4)
    lines = [
        NO_QUOTE_NOTE,
        f"claims classified: {m['claims']} ({skipped} with gold_kind {NOT_SUPPORTED} skipped)",
        f"compare_kinds: {','.join(m['compare_kinds'])}",
        "",
        header + "".join(k.rjust(width) for k in CLAIM_KINDS),
    ]
    for gold in CLAIM_KINDS:
        row = m["confusion"][gold]
        lines.append(
            gold.ljust(width + 4) + "".join(str(row[k]).rjust(width) for k in CLAIM_KINDS)
        )
    lines += [
        "",
        f"correct: {m['correct']} of {m['claims']}",
        f"gold finding and design_choice kept for comparison: {m['gold_keep_kept']} of "
        f"{m['gold_keep']} ({_fmt(m['gold_keep_kept_share'])})",
        f"gold trivia and background excluded: {m['gold_exclude_excluded']} of "
        f"{m['gold_exclude']} ({_fmt(m['gold_exclude_excluded_share'])})",
        dev_common.format_totals(usage),
    ]
    return "\n".join(lines)


async def run_claims(set_path: Path, agent, ledger, out_dir: Path) -> dict[str, Any]:
    """Classify the claim set, score it, write the CSV and summary JSON."""
    data = load_set(set_path)
    items = [i for i in data["claims"] if i["gold_kind"] != NOT_SUPPORTED]
    skipped = len(data["claims"]) - len(items)
    claims, titles = build_claims(items)
    classified = await agent.classify(claims, titles)
    predicted = {claim.id: claim.kind for claim in classified}
    compare_kinds = get_settings().compare_kind_set()
    metrics = score_kinds(items, predicted, compare_kinds)
    usage = dev_common.totals(dev_common.ledger_rows(ledger))

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "dev_claims.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CLAIM_CSV_FIELDS)
        writer.writeheader()
        for item in items:
            kind = predicted[item["item"]]
            writer.writerow({
                "item": item["item"], "paper": item["paper"], "gold_kind": item["gold_kind"],
                "predicted_kind": kind, "compared": kind in compare_kinds,
            })
    summary = {
        "set": str(set_path),
        "set_name": data.get("name"),
        "run_id": ledger.run_id,
        "deployment": getattr(agent, "_openai_deployment", None),
        "quotes": "claim text sent in place of the quote",
        "skipped_not_supported": skipped,
        "metrics": metrics,
        "usage": usage,
        "classifier": dict(agent.last_stats),
    }
    (out_dir / "dev_claims_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(kinds_report(metrics, usage, skipped))
    return summary


def _write_jsonl(path: Path, records) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    edges = sub.add_parser("edges", help="score the Comparator on a dev edge set")
    edges.add_argument("--set", type=Path, default=DEFAULT_SET)
    edges.add_argument("--max-usd", type=float, default=1.00)
    edges.add_argument(
        "--kind-filter", action="store_true",
        help="also score only the pairs whose two claims have a kind in compare_kinds",
    )
    claims = sub.add_parser("claims", help="score the claim kind classifier on a dev claim set")
    claims.add_argument("--set", type=Path, default=DEFAULT_CLAIMS_SET)
    claims.add_argument("--max-usd", type=float, default=1.00)
    args = parser.parse_args()
    configure_logging()

    dev_common.prepare_env(args.max_usd, f"dev-{args.command}")
    from src.agents.claim_classifier import ClaimClassifierAgent
    from src.agents.comparator import ComparatorAgent
    from src.core.ledger import get_ledger

    ledger = get_ledger()
    classifier = None
    if args.command == "claims":
        agent, written = ClaimClassifierAgent(), "dev_claims"
    else:
        agent, written = ComparatorAgent(), "dev_edges"
        if args.kind_filter:
            classifier = ClaimClassifierAgent()

    async def go() -> None:
        try:
            if args.command == "claims":
                await run_claims(args.set, agent, ledger, ledger.run_dir)
            else:
                await run_edges(args.set, agent, ledger, ledger.run_dir, classifier)
        finally:
            await agent.close()
            if classifier is not None:
                await classifier.close()

    try:
        asyncio.run(go())
    except BudgetExceededError as exc:
        usage = dev_common.totals(dev_common.ledger_rows(ledger))
        print(f"Stopped: {exc}. No metrics written.\n{dev_common.format_totals(usage)}")
        return dev_common.BUDGET_EXIT_CODE
    print(f"\nWrote {ledger.run_dir / (written + '.csv')} and {written}_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
