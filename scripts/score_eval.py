"""Score judged samples: edge precision, missed relations, claims and judge agreement.

Usage:
    python scripts/score_eval.py --keys <sample dir> --labels <labels dir> --out <file.md>
                                 [--replay runs/<run_id>/replay_<label>.jsonl
                                  --replay-labels <replay sample dir>]

--keys holds the key_<file>.csv files (and sample_manifest.json) from
sample_eval.py or dev_keys.py; only the files whose key is present are
scored. --labels holds labels_sonnet.csv, labels_opus.csv and adjudicated.csv
(see src/eval/labels.py). With --replay, --replay-labels is the folder
sample_eval.py --replay wrote for that replay, with its own label files; the
replay's edges get the same edge tables.

Any key item without a valid label from both judges, a disagreement without
an adjudicated row, or a label for an unknown item stops the script with the
full list before anything is written. The formulas are written into the
output; see src/eval/stats.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.sample_eval import replay_edges  # noqa: E402
from src.eval import files  # noqa: E402
from src.eval.labels import (  # noqa: E402
    CLAIM_LABELS,
    CORRECT,
    EDGE_LABELS,
    JUDGE_FILES,
    MISSED,
    REAL_CONTRADICTION,
    RELATED,
    UNSURE,
    LabelError,
    Labels,
    load_labels,
)
from src.eval.stats import (  # noqa: E402
    Estimate,
    Stratum,
    cohen_kappa,
    estimated_count,
    raw_agreement,
    share,
    shifted,
    stratified_share,
)

KeyRows = list[dict[str, str]]

FPC_NOTE = (
    "No finite population correction is applied: the judged items are treated as a sample "
    "of the system's outputs, including strata that were taken whole."
)
METHOD = [
    "## Method",
    "",
    "Final label: the label both judges gave, or the adjudicated row where one exists. "
    "Unsure is left out of every share and counted separately.",
    "",
    "Intervals are 95 percent (z = 1.96). For x of n judged items the Wilson interval is",
    "",
    "```",
    "c = (x + z^2/2) / (n + z^2)",
    "w = z * sqrt(x*(n - x)/n + z^2/4) / (n + z^2)",
    "[L, U] = [c - w, c + w]",
    "```",
    "",
    "A share over strata h (population N_h, n_h judged, x_h counted, p_h = x_h/n_h, "
    "Wilson interval [L_h, U_h]) is combined with the MOVER approach for combining Wilson "
    "intervals (Zou and Donner, 2008): each side of each stratum's Wilson interval is treated "
    "as a normal margin and the margins are added in quadrature, side by side:",
    "",
    "```",
    "W_h = N_h / sum(N)          (item weight N_h / n_h, normalized)",
    "p = sum(W_h * p_h)",
    "lower = p - sqrt(sum((W_h * (p_h - L_h))^2))",
    "upper = p + sqrt(sum((W_h * (U_h - p_h))^2))     clipped to [0, 1]",
    "```",
    "",
    "With one stratum this is the Wilson interval. An estimated count (missed relations) "
    "uses N_h in place of W_h and is clipped to [0, sum(N)]. Strata with no judged item "
    "are left out and named.",
    "",
    FPC_NOTE,
    "",
    "Cohen's kappa = (p_o - p_e) / (1 - p_e), p_o the raw agreement and p_e the sum over "
    "labels of the product of both judges' label shares. When p_e = 1 (both judges used "
    "one and the same label) kappa is undefined and only the raw agreement is shown.",
    "",
]


class ScoreError(Exception):
    """The key files cannot be scored; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"{len(problems)} problems")
        self.problems = problems


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def load_keys(keys_dir: Path) -> dict[str, KeyRows]:
    """Key rows per sample file, for the key files present in ``keys_dir``."""
    return {
        name: files.read_csv(keys_dir / files.key_name(name))
        for name in files.SAMPLE_PREFIX
        if (keys_dir / files.key_name(name)).is_file()
    }


def check_keys(keys: dict[str, KeyRows], where: str) -> list[str]:
    """Item prefixes, unique items and one population size per stratum."""
    if not keys:
        return [f"{where}: no key files"]
    problems: list[str] = []
    seen: set[str] = set()
    for name, rows in keys.items():
        prefix, key_file = files.SAMPLE_PREFIX[name], files.key_name(name)
        populations: dict[str, set[str]] = {}
        sampled: Counter[str] = Counter()
        for row in rows:
            item = row["item"]
            if not item.startswith(prefix):
                problems.append(f"{key_file}: {item} does not start with {prefix}")
            if item in seen:
                problems.append(f"{key_file}: {item} appears more than once")
            seen.add(item)
            population = row["stratum_population"]
            if not population.isdigit():
                problems.append(f"{key_file}: {item} stratum_population {population!r}")
                continue
            populations.setdefault(row["stratum"], set()).add(population)
            sampled[row["stratum"]] += 1
        for stratum, sizes in populations.items():
            if len(sizes) > 1:
                problems.append(f"{key_file}: stratum {stratum} has two population sizes")
            elif sampled[stratum] > int(next(iter(sizes))):
                problems.append(f"{key_file}: stratum {stratum} has more items than its population")
    return problems


def check_replay(replay_rows: list[dict[str, Any]], rows: KeyRows) -> list[str]:
    """Every replay key must be a replay edge (source, target, type); populations must match."""
    edges = replay_edges(replay_rows)
    by_pair = {(e["source_claim_id"], e["target_claim_id"]): e["type"] for e in edges}
    per_type = Counter(e["type"] for e in edges)
    problems = [
        f"replay key {r['item']}: no {r['system_outcome']} edge "
        f"{r['claim_a_id']} -> {r['claim_b_id']} in the replay file"
        for r in rows
        if by_pair.get((r["claim_a_id"], r["claim_b_id"])) != r["system_outcome"]
    ]
    for stratum, population in {r["stratum"]: r["stratum_population"] for r in rows}.items():
        if str(per_type[stratum]) != population:
            problems.append(
                f"replay key stratum {stratum}: population {population}, "
                f"replay file has {per_type[stratum]} edges"
            )
    return problems


def read_manifest(keys_dir: Path) -> dict[str, Any]:
    path = keys_dir / files.SAMPLE_MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------


def _md(value: Any) -> str:
    return files.cell(value).replace("|", "\\|")


def table(header: tuple[str, ...], rows: list[tuple[Any, ...]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    return lines + ["| " + " | ".join(_md(v) for v in row) + " |" for row in rows] + [""]


def fmt_share(estimate: Estimate | None) -> str:
    if estimate is None:
        return "n/a"
    return f"{estimate.value:.3f} [{estimate.low:.3f}, {estimate.high:.3f}]"


def fmt_count(estimate: Estimate | None) -> str:
    if estimate is None:
        return "n/a"
    return f"{estimate.value:.1f} [{estimate.low:.1f}, {estimate.high:.1f}]"


def fmt_kappa(value: float | None) -> str:
    return "undefined (one label only)" if value is None else f"{value:.3f}"


def _left_out(estimate: Estimate | None) -> list[str]:
    if estimate is None or not estimate.left_out:
        return []
    return [f"Left out, no judged item: {', '.join(estimate.left_out)}", ""]


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _groups(rows: KeyRows) -> dict[str, KeyRows]:
    out: dict[str, KeyRows] = {}
    for row in rows:
        out.setdefault(row["stratum"], []).append(row)
    return dict(sorted(out.items()))


def strata(rows: KeyRows, labels: Labels, counted: tuple[str, ...]) -> list[Stratum]:
    """One Stratum per key stratum: labels in ``counted`` among the non-Unsure labels."""
    out = []
    for name, group in _groups(rows).items():
        judged = [labels.final[r["item"]].label for r in group]
        judged = [label for label in judged if label != UNSURE]
        out.append(Stratum(
            name, sum(label in counted for label in judged), len(judged),
            int(group[0]["stratum_population"]),
        ))
    return out


def edge_section(title: str, rows: KeyRows, labels: Labels) -> list[str]:
    """(a) labels, correct and precision per type and weighted; (b) related share."""
    lines = [f"## {title}", ""]
    if not rows:
        return lines + ["No items.", ""]
    body = []
    for name, group in _groups(rows).items():
        tally = Counter(labels.final[r["item"]].label for r in group)
        body.append((name, group[0]["stratum_population"], len(group),
                     *(tally[label] for label in EDGE_LABELS)))
    lines += ["### Labels per type", "", *table(("type", "population", "sampled", *EDGE_LABELS), body)]
    for heading, counted in (
        ("Precision (Correct)", (CORRECT,)),
        ("Related share (Correct, Wrong type or Wrong direction)", RELATED),
    ):
        st = strata(rows, labels, counted)
        weighted = stratified_share(st)
        body = [(s.name, s.population, s.judged, s.successes, fmt_share(share(s.successes, s.judged)))
                for s in st]
        body.append(("all types, weighted", sum(s.population for s in st),
                     sum(s.judged for s in st), sum(s.successes for s in st), fmt_share(weighted)))
        lines += [f"### {heading}", "",
                  *table(("type", "population", "judged", "count", "share [95% interval]"), body),
                  *_left_out(weighted)]
    return lines


def missed_section(title: str, rows: KeyRows, labels: Labels) -> tuple[list[str], Estimate | None]:
    """(c) missed share per stratum and the estimated number of missed relations."""
    lines = [f"## {title}", ""]
    if not rows:
        return lines + ["No items.", ""], None
    st = strata(rows, labels, (MISSED,))
    groups = _groups(rows)
    body = [
        (s.name, s.population, len(groups[s.name]), s.judged, s.successes,
         len(groups[s.name]) - s.judged, fmt_share(share(s.successes, s.judged)))
        for s in st
    ]
    lines += table(
        ("stratum", "population", "sampled", "judged", MISSED, UNSURE,
         "missed share [95% interval]"),
        body,
    )
    estimate = estimated_count(st)
    population = sum(s.population for s in st)
    lines += [f"Estimated missed relations among all {population} pairs: {fmt_count(estimate)}", ""]
    lines += _left_out(estimate)
    types = Counter(
        labels.final[r["item"]].should_be or "judges differ"
        for r in rows if labels.final[r["item"]].label == MISSED
    )
    if types:
        lines += ["Missed relations by the type the judges named (sample counts):", "",
                  *table(("should_be", "count"), sorted(types.items()))]
    return lines, estimate


def dropped_section(rows: KeyRows, labels: Labels) -> tuple[list[str], int | None]:
    """(d) how many dropped contradictions were real (a census, so the count is exact)."""
    lines = ["## Dropped contradictions (D)", ""]
    if not rows:
        return lines + ["No items.", ""], None
    tally = Counter(labels.final[r["item"]].label for r in rows)
    real = sum(tally[label] for label in REAL_CONTRADICTION)
    lines += table(("label", "count"), [(label, tally[label]) for label in EDGE_LABELS])
    lines += [
        f"Real contradictions (Correct or Wrong direction): {real} of {len(rows)} dropped "
        f"({len(rows) - tally[UNSURE]} judged, {tally[UNSURE]} {UNSURE}). Every dropped "
        "contradiction is judged, so this count is exact.",
        "",
    ]
    return lines, real


def total_section(
    rejected: Estimate | None, real: int | None, manifest: dict[str, Any]
) -> list[str]:
    """Missed relations: R estimate plus the exact D count."""
    lines = ["## Missed relations, total", ""]
    if rejected is None and real is None:
        return lines + ["No rejected pairs or dropped contradictions were judged.", ""]
    body = [
        ("R: rejected compared pairs, estimated", fmt_count(rejected)),
        ("D: dropped contradictions that were real, counted", "n/a" if real is None else real),
    ]
    if rejected is not None and real is not None:
        total: Any = fmt_count(shifted(rejected, real))
    else:
        total = fmt_count(rejected) if rejected is not None else real
    body.append(("Total", total))
    lines += table(("part", "missed relations [95% interval]"), body)
    never = manifest.get("never_sampled")
    if never:
        listed = " and ".join(f"{k} {v}" for k, v in never.items())
        lines += [f"Never sampled and not in the total: {listed} compared pairs.", ""]
    lines += ["Cut pairs (K) were never compared and are estimated separately.", ""]
    return lines


def claims_section(rows: KeyRows, labels: Labels) -> list[str]:
    """(e) labels per paper, quote_supports share, system kind against final label."""
    lines = ["## Claims (C)", ""]
    if not rows:
        return lines + ["No items.", ""]
    body, quote_body, quote_strata = [], [], []
    for name, group in _groups(rows).items():
        final = [labels.final[r["item"]] for r in group]
        tally = Counter(f.label for f in final)
        yes = sum(f.quote_supports == "yes" for f in final)
        paper = group[0].get("paper") or name
        body.append((paper, group[0]["stratum_population"], len(group),
                     *(tally[label] for label in CLAIM_LABELS)))
        quote_body.append((paper, len(final), yes, fmt_share(share(yes, len(final)))))
        quote_strata.append(Stratum(name, yes, len(final), int(group[0]["stratum_population"])))
    weighted = stratified_share(quote_strata)
    quote_body.append(("all papers, weighted", sum(s.judged for s in quote_strata),
                       sum(s.successes for s in quote_strata), fmt_share(weighted)))
    lines += ["### Labels per paper", "",
              *table(("paper", "population", "sampled", *CLAIM_LABELS), body)]
    lines += ["### Quote supports the claim", "",
              *table(("paper", "judged", "yes", "share [95% interval]"), quote_body)]
    by_verified: dict[str, list[str]] = {}
    for r in rows:
        by_verified.setdefault(r["quote_verified"] or "(none)", []).append(
            labels.final[r["item"]].quote_supports
        )
    lines += ["### Quote supports the claim, by quote_verified", "", *table(
        ("quote_verified", "judged", "yes", "share [95% interval]"),
        [(k, len(v), v.count("yes"), fmt_share(share(v.count("yes"), len(v))))
         for k, v in sorted(by_verified.items())],
    )]
    cross: dict[str, Counter[str]] = {}
    for r in rows:
        cross.setdefault(r["system_outcome"] or "(none)", Counter())[labels.final[r["item"]].label] += 1
    lines += ["### System kind against final label", "", *table(
        ("system kind", *CLAIM_LABELS),
        [(kind, *(c[label] for label in CLAIM_LABELS)) for kind, c in sorted(cross.items())],
    )]
    return lines


def agreement_rows(name: str, rows: KeyRows, labels: Labels) -> list[tuple[Any, ...]]:
    """(f) raw agreement and kappa on the full label, plus the binary or quote splits."""
    items = [r["item"] for r in rows]
    if not items:
        return []
    first, second = (labels.judges[j] for j in JUDGE_FILES)
    a = [first[i].label for i in items]
    b = [second[i].label for i in items]
    out = [(name, "label", len(items), f"{raw_agreement(a, b):.3f}", fmt_kappa(cohen_kappa(a, b)))]
    if name in (files.EDGES_SAMPLE, files.DROPPED_SAMPLE):
        a2, b2 = [x == CORRECT for x in a], [x == CORRECT for x in b]
        out.append((name, "Correct or not", len(items), f"{raw_agreement(a2, b2):.3f}",
                    fmt_kappa(cohen_kappa(a2, b2))))
    if name == files.CLAIMS_SAMPLE:
        qa = [first[i].quote_supports for i in items]
        qb = [second[i].quote_supports for i in items]
        out.append((name, "quote_supports", len(items), f"{raw_agreement(qa, qb):.3f}",
                    fmt_kappa(cohen_kappa(qa, qb))))
    return out


def agreement_section(keys: dict[str, KeyRows], labels: Labels, title: str) -> list[str]:
    body = [row for name, rows in keys.items() for row in agreement_rows(name, rows, labels)]
    header = ("file", "on", "items", "raw agreement", "Cohen's kappa")
    lines = [f"## {title}", "", *table(header, body)]
    if labels.should_be_differs:
        lines += [f"Both judges said Missed but named different types: "
                  f"{', '.join(labels.should_be_differs)}", ""]
    return lines


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _load(
    keys_dir: Path, labels_dir: Path, problems: list[str], where: str
) -> tuple[dict[str, KeyRows], Labels | None]:
    keys = load_keys(keys_dir)
    found = check_keys(keys, where)
    problems += found
    if found:
        return keys, None
    try:
        return keys, load_labels(labels_dir, [r["item"] for rows in keys.values() for r in rows])
    except LabelError as exc:
        problems += [f"{where}: {p}" for p in exc.problems]
        return keys, None


def score(
    keys_dir: Path,
    labels_dir: Path,
    replay: Path | None = None,
    replay_labels: Path | None = None,
) -> str:
    """Return the markdown report; raise ScoreError listing every problem found."""
    problems: list[str] = []
    keys, labels = _load(keys_dir, labels_dir, problems, "keys")
    replay_keys: dict[str, KeyRows] = {}
    replay_set: Labels | None = None
    if replay is not None and replay_labels is not None:
        replay_keys, replay_set = _load(replay_labels, replay_labels, problems, "replay")
        if replay_set is not None:
            if files.EDGES_SAMPLE not in replay_keys or len(replay_keys) != 1:
                problems.append(f"replay: {replay_labels} must hold only key_edges_sample.csv")
            else:
                problems += check_replay(files.read_jsonl(replay), replay_keys[files.EDGES_SAMPLE])
    if problems or labels is None:
        raise ScoreError(problems)

    manifest = read_manifest(keys_dir)
    source = manifest.get("run_id") or manifest.get("dev_set") or "not recorded"
    lines = [
        "# Evaluation scores", "",
        f"- Keys: {keys_dir}", f"- Labels: {labels_dir}",
        f"- Source: {source} (seed {manifest.get('seed', 'not recorded')})",
        f"- Scored files: {', '.join(keys)}", "",
        *METHOD,
    ]
    if files.EDGES_SAMPLE in keys:
        lines += edge_section("Edges (E)", keys[files.EDGES_SAMPLE], labels)
    rejected = real = None
    if files.REJECTED_SAMPLE in keys:
        part, rejected = missed_section("Rejected compared pairs (R)",
                                        keys[files.REJECTED_SAMPLE], labels)
        lines += part
    if files.CUT_SAMPLE in keys:
        lines += missed_section("Cut pairs (K)", keys[files.CUT_SAMPLE], labels)[0]
    if files.DROPPED_SAMPLE in keys:
        part, real = dropped_section(keys[files.DROPPED_SAMPLE], labels)
        lines += part
    if files.REJECTED_SAMPLE in keys or files.DROPPED_SAMPLE in keys:
        lines += total_section(rejected, real, manifest)
    if files.CLAIMS_SAMPLE in keys:
        lines += claims_section(keys[files.CLAIMS_SAMPLE], labels)
    lines += agreement_section(keys, labels, "Judge agreement")
    if replay is not None and replay_set is not None:
        title = f"Replay {replay.stem}"
        lines += edge_section(f"{title}: edges", replay_keys[files.EDGES_SAMPLE], replay_set)
        lines += agreement_section(replay_keys, replay_set, f"{title}: judge agreement")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keys", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="replay_<label>.jsonl")
    parser.add_argument("--replay-labels", type=Path, help="sample_eval.py --replay folder")
    args = parser.parse_args()
    if (args.replay is None) != (args.replay_labels is None):
        parser.error("--replay and --replay-labels go together")
    try:
        report = score(args.keys, args.labels, args.replay, args.replay_labels)
    except ScoreError as exc:
        print(f"Cannot score, {len(exc.problems)} problems:")
        print("\n".join(f"- {p}" for p in exc.problems))
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
