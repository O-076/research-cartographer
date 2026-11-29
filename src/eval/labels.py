"""Label sets, the three label files and the final label of every judged item.

Each label file (labels_sonnet.csv, labels_opus.csv, adjudicated.csv) has the
columns item, label, should_be, confidence, note and, for claim items,
quote_supports. The item prefix names the sample file: C claims, E edges,
R rejected pairs, K cut pairs, D dropped contradictions.

Every row of every file is checked the same way. The final label of an item
is the adjudicated row when there is one, else the label both judges gave;
judges who disagree on the label (or, for claims, on quote_supports) need an
adjudicated row. When both judges say Missed but name different types,
should_be is left empty and counted as differing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from src.agents.comparator import RELATIONS
from src.eval.files import CLAIMS_SAMPLE, SAMPLE_PREFIX, read_csv

CORRECT = "Correct"
WRONG_TYPE = "Wrong type"
WRONG_DIRECTION = "Wrong direction"
SHOULD_BE_NONE = "Should be none"
UNSURE = "Unsure"
NO_RELATION = "No relation"
MISSED = "Missed"
EDGE_LABELS: tuple[str, ...] = (CORRECT, WRONG_TYPE, WRONG_DIRECTION, SHOULD_BE_NONE, UNSURE)
PAIR_LABELS: tuple[str, ...] = (NO_RELATION, MISSED, UNSURE)
CLAIM_LABELS: tuple[str, ...] = ("Finding", "Design choice", "Trivia", "Background", "Not supported")
YES_NO: tuple[str, ...] = ("yes", "no")
# Related: the pair holds some relation even when the type or direction is wrong.
RELATED: tuple[str, ...] = (CORRECT, WRONG_TYPE, WRONG_DIRECTION)
# A dropped contradiction was a real one when judged Correct or Wrong direction.
REAL_CONTRADICTION: tuple[str, ...] = (CORRECT, WRONG_DIRECTION)

CLAIM_PREFIX = SAMPLE_PREFIX[CLAIMS_SAMPLE]
LABEL_SETS: dict[str, tuple[str, ...]] = {
    "C": CLAIM_LABELS,
    "E": EDGE_LABELS,
    "R": PAIR_LABELS,
    "K": PAIR_LABELS,
    "D": EDGE_LABELS,
}
JUDGE_FILES: tuple[str, ...] = ("labels_sonnet.csv", "labels_opus.csv")
ADJUDICATED_FILE = "adjudicated.csv"
REQUIRED_COLUMNS = ("item", "label")


@dataclass(frozen=True, slots=True)
class Label:
    """One label row, normalized to the canonical spelling."""

    label: str
    should_be: str = ""
    quote_supports: str = ""


@dataclass
class Labels:
    """Both judges' labels, the adjudicated rows and the final label per item."""

    judges: dict[str, dict[str, Label]]
    adjudicated: dict[str, Label]
    final: dict[str, Label]
    should_be_differs: list[str]


class LabelError(Exception):
    """The label files cannot be scored; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"{len(problems)} label problems")
        self.problems = problems


def normalize(value: str | None, allowed: Iterable[str]) -> str | None:
    """Canonical spelling of ``value`` in ``allowed`` (case and outer spaces ignored), or None."""
    wanted = " ".join((value or "").split()).casefold()
    return next((a for a in allowed if a.casefold() == wanted), None)


def _read_file(
    path: Path, items: set[str], problems: list[str]
) -> tuple[dict[str, Label], set[str]]:
    """Valid labels by item, and every key item the file has a row for."""
    rows = read_csv(path)
    if rows and any(c not in rows[0] for c in REQUIRED_COLUMNS):
        problems.append(f"{path.name}: needs the columns {', '.join(REQUIRED_COLUMNS)}")
        return {}, set(items)
    labels: dict[str, Label] = {}
    seen: set[str] = set()
    for row in rows:
        item = (row.get("item") or "").strip()
        where = f"{path.name}: {item or '(no item)'}"
        if item not in items:
            problems.append(f"{where} is not an item of the key files")
            continue
        if item in seen:
            problems.append(f"{where} appears more than once")
            continue
        seen.add(item)
        allowed = LABEL_SETS[item[0]]
        label = normalize(row.get("label"), allowed)
        if label is None:
            problems.append(
                f"{where} label {row.get('label')!r} is not one of: {', '.join(allowed)}"
            )
            continue
        should_be = normalize(row.get("should_be"), RELATIONS) or ""
        if label == MISSED and not should_be:
            problems.append(
                f"{where} is Missed but should_be {row.get('should_be')!r} is not one of: "
                + ", ".join(RELATIONS)
            )
            continue
        quote = ""
        if item.startswith(CLAIM_PREFIX):
            quote = normalize(row.get("quote_supports"), YES_NO) or ""
            if not quote:
                problems.append(
                    f"{where} quote_supports {row.get('quote_supports')!r} is not yes or no"
                )
                continue
        labels[item] = Label(label, should_be if label == MISSED else "", quote)
    return labels, seen


def _agree(a: Label, b: Label) -> bool:
    return a.label == b.label and a.quote_supports == b.quote_supports


def load_labels(labels_dir: Path, items: Iterable[str]) -> Labels:
    """Read and check the label files for ``items``; raise LabelError listing every problem."""
    wanted = sorted(set(items))
    item_set = set(wanted)
    problems: list[str] = []
    judges: dict[str, dict[str, Label]] = {}
    for name in JUDGE_FILES:
        path = labels_dir / name
        if not path.is_file():
            problems.append(f"{name}: file not found in {labels_dir}")
            judges[name] = {}
            continue
        judges[name], seen = _read_file(path, item_set, problems)
        problems += [f"{name}: {item} has no label" for item in wanted if item not in seen]
    adjudicated_path = labels_dir / ADJUDICATED_FILE
    adjudicated = (
        _read_file(adjudicated_path, item_set, problems)[0] if adjudicated_path.is_file() else {}
    )
    first, second = (judges[name] for name in JUDGE_FILES)
    final: dict[str, Label] = {}
    differs: list[str] = []
    for item in wanted:
        a, b = first.get(item), second.get(item)
        if item in adjudicated:
            final[item] = adjudicated[item]
        elif a is None or b is None:
            continue
        elif not _agree(a, b):
            problems.append(
                f"{item}: judges disagree ({a.label} / {b.label}"
                + (f", quote_supports {a.quote_supports} / {b.quote_supports}"
                   if a.quote_supports != b.quote_supports else "")
                + f") and {ADJUDICATED_FILE} has no row"
            )
        else:
            should_be = a.should_be if a.should_be == b.should_be else ""
            if a.should_be != b.should_be:
                differs.append(item)
            final[item] = Label(a.label, should_be, a.quote_supports)
    if problems:
        raise LabelError(problems)
    return Labels(judges, adjudicated, final, differs)
