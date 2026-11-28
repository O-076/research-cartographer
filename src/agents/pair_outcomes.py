"""Fold Comparator stage events into one outcome per compared pair.

The Comparator emits ``batch``, ``row``, ``strength`` and ``check`` events
(``ComparatorAgent._emit``). ``fold_events`` turns the events of a set of
pairs into one record per pair and ``decide`` names the stage at which each
pair lost its edge. Both the Comparator's ``compared_pairs.jsonl`` log and
``scripts/score_dev.py`` use these functions, so the two never disagree.
"""

from __future__ import annotations

import json
from typing import Any

# Row statuses and rejection reasons of comparator.classify_rows.
ROW_ACCEPTED, ROW_NONE, ROW_REJECTED = "accepted", "none", "rejected"
BAD_PAIR, BAD_RELATION, BAD_DIRECTION = "bad pair number", "bad relation", "bad direction"
BAD_STRENGTH, DUPLICATE, OTHER = "bad strength", "duplicate", "other"

# dropped_at values set by decide; an empty value means the edge was kept.
OMITTED = "omitted"
MODEL_NONE = "model_none"
VALIDATION = "validation"
STRENGTH_FILTER = "strength_filter"
CONTRADICTION_CHECK = "contradiction_check"
BATCH_FAILED = "batch_failed"
NOT_SENT = "not_sent"
KEPT_LABEL = "kept"

# Outcomes in compared_pairs.jsonl besides the edge type of a kept edge.
DROPPED_BY_CHECK = "dropped_by_check"
BUDGET_SKIPPED = "budget_skipped"
_OUTCOME_FOR_DROP = {
    OMITTED: OMITTED,
    MODEL_NONE: MODEL_NONE,
    VALIDATION: VALIDATION,
    STRENGTH_FILTER: STRENGTH_FILTER,
    BATCH_FAILED: BATCH_FAILED,
    NOT_SENT: BUDGET_SKIPPED,  # only a spend-cap stop leaves a selected batch unsent
}

PairIds = tuple[str, str]


def raw_value(value: Any) -> str:
    """A raw reply value as returned: strings as is, anything else as JSON."""
    return value if isinstance(value, str) else json.dumps(value)


def check_reason(check: dict[str, Any]) -> str:
    if check.get("skipped"):
        return "skipped: spend cap reached"
    if check.get("error"):
        return f"check failed: {check['error']}"
    return (
        f"same_scope={json.dumps(check.get('same_scope'))} "
        f"conflict={json.dumps(check.get('conflict'))}: {check.get('reason', '')}"
    )


def fold_events(
    pairs: list[PairIds], events: list[dict[str, Any]]
) -> tuple[dict[PairIds, dict[str, Any]], list[dict[str, Any]]]:
    """Fold stage events into one record per pair (claim A id, claim B id).

    Returns (records by pair, rejected rows). A record holds the batch, every
    reply row matched to the pair, the strength and check stages, the raw
    relation, direction and strength of the shown row (the accepted row if
    any, else the first matched row), ``dropped_at`` and ``drop_reason``.
    Rejected rows are reply rows that match no pair, plus repeat rows for a
    pair, each with the batch number and the row exactly as returned.
    """
    records: dict[PairIds, dict[str, Any]] = {
        tuple(pair): {"batch": None, "batch_status": None, "rows": [],
                      "strength": None, "check": None}
        for pair in pairs
    }
    rejected_rows: list[dict[str, Any]] = []
    for event in events:
        kind, batch = event["event"], event["batch"]
        if kind == "batch":
            for pair in event["pairs"]:
                record = records[tuple(pair)]
                record["batch"], record["batch_status"] = batch, event["status"]
                if event.get("error"):
                    record["batch_error"] = event["error"]
            continue
        pair = event.get("pair")
        if kind == "row" and pair is None and event["status"] == ROW_NONE:
            continue  # a NONE row is model_none, never a rejected row
        if kind == "row" and pair is None:
            reason = event["reason"] or BAD_PAIR
            rejected_rows.append({"batch": batch, "row": event["row"], "reason": reason})
            continue
        record = records[tuple(pair)]
        if kind == "row":
            row = {"row": event["row"], "status": event["status"], "reason": event["reason"]}
            record["rows"].append(row)
            if event["reason"] == DUPLICATE:
                rejected_rows.append({
                    "batch": batch, "row": event["row"], "reason": DUPLICATE,
                    "pair_number": event["row"][0],
                })
        elif kind in ("strength", "check"):
            record[kind] = {k: v for k, v in event.items() if k not in ("event", "batch", "pair")}

    for record in records.values():
        decide(record)
    return records, rejected_rows


def shown_row(record: dict[str, Any]) -> dict[str, Any] | None:
    """The accepted row of a record if any, else its first matched row."""
    rows = record["rows"]
    accepted = [r for r in rows if r["status"] == ROW_ACCEPTED]
    return accepted[0] if accepted else (rows[0] if rows else None)


def decide(record: dict[str, Any]) -> None:
    """Set the raw columns, ``dropped_at`` and ``drop_reason`` of one record."""
    shown = shown_row(record)
    raw = shown["row"] if shown else None
    for key, index in (("raw_relation", 1), ("raw_direction", 2), ("raw_strength", 3)):
        # Short NONE rows may lack the later fields.
        has_field = isinstance(raw, list) and len(raw) > index
        record[key] = raw_value(raw[index]) if has_field else ""
    strength, check = record["strength"], record["check"]
    if record["batch_status"] is None:
        dropped, reason = NOT_SENT, "batch not sent"
    elif record["batch_status"] != "ok":
        dropped = BATCH_FAILED
        reason = f"{record['batch_status']}: {record.get('batch_error', '')}".rstrip(": ")
    elif shown is None:
        dropped, reason = OMITTED, "pair not listed in the reply"
    elif shown["status"] == ROW_NONE:
        dropped, reason = MODEL_NONE, "row labelled NONE"
    elif shown["status"] == ROW_REJECTED:
        dropped, reason = VALIDATION, shown["reason"]
    elif strength is not None and not strength["passed"]:
        dropped = STRENGTH_FILTER
        reason = f"strength {strength['strength']} < threshold {strength['threshold']}"
    elif check is not None and not check["keep"]:
        dropped, reason = CONTRADICTION_CHECK, check_reason(check)
    else:
        dropped, reason = "", ""
    record["dropped_at"], record["drop_reason"] = dropped, reason


def compared_outcome(record: dict[str, Any]) -> str | None:
    """The compared_pairs.jsonl outcome of a decided record; None for a kept edge."""
    dropped = record["dropped_at"]
    if not dropped:
        return None
    if dropped == CONTRADICTION_CHECK:
        return BUDGET_SKIPPED if (record["check"] or {}).get("skipped") else DROPPED_BY_CHECK
    return _OUTCOME_FOR_DROP[dropped]


def reply_fields(record: dict[str, Any]) -> tuple[Any, Any, Any]:
    """(strength, direction, reason) the model gave for the pair, None where absent.

    The strength is the parsed value when the row passed validation, else the
    raw value; direction and reason are as returned.
    """
    shown = shown_row(record)
    raw = shown["row"] if shown else None
    fields = [raw[i] if isinstance(raw, list) and len(raw) > i else None for i in (3, 2, 4)]
    if record["strength"] is not None:
        fields[0] = record["strength"]["strength"]
    return fields[0], fields[1], fields[2]
