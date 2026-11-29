"""Write blinded edge and key files for a dev edge set, so the baseline is scored like a run.

Usage:
    python scripts/dev_keys.py [--dev eval/dev/edges_dev_v1.json] --out runs/<folder>

Reads the dev set at run time and writes edges_sample.csv with the columns
sample_eval.py uses (the set's items kept, claim_a and claim_b in the set's
order, system_type from baseline_type) and key_edges_sample.csv with
stratum = the baseline type, stratum_population from sampling.stratum_totals
and stratum_sample from sampling.plan, plus sample_manifest.json. The judges
label edges_sample.csv and score_eval.py scores it with the same formulas
as a run.

The output holds dev set text: --out must be outside the repository or
under runs/ or scratch/ (both gitignored). Makes no model or network calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.sample_eval import size_lines  # noqa: E402
from scripts.score_dev import DEFAULT_SET  # noqa: E402
from src.eval import files  # noqa: E402
from src.eval.export import EDGE_TYPES  # noqa: E402

IGNORED_DIRS = ("runs", "scratch")


class DevKeysError(Exception):
    """The dev set cannot be turned into key files; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"{len(problems)} problems")
        self.problems = problems


def _count(value: Any) -> str | None:
    """A stratum size as a digit string, or None when it is not a whole number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        return None
    return str(int(value))


def build(data: dict[str, Any]) -> tuple[list[dict], list[dict], list[str]]:
    """Blinded rows, key rows and warnings; raise DevKeysError listing every problem."""
    sampling = data.get("sampling") or {}
    plan, totals = sampling.get("plan") or {}, sampling.get("stratum_totals") or {}
    prefix = files.SAMPLE_PREFIX[files.EDGES_SAMPLE]
    problems: list[str] = []
    seen: set[str] = set()
    blinded, keys = [], []
    for pair in data.get("pairs") or []:
        item, stratum = str(pair.get("item")), str(pair.get("stratum"))
        baseline = str(pair.get("baseline_type") or "")
        if not item.startswith(prefix):
            problems.append(f"{item}: item does not start with {prefix}")
        if item in seen:
            problems.append(f"{item}: item appears more than once")
        seen.add(item)
        if stratum.casefold() != baseline.casefold():
            problems.append(f"{item}: stratum {stratum!r} differs from baseline_type {baseline!r}")
        if baseline.lower() not in EDGE_TYPES:
            problems.append(f"{item}: baseline_type {baseline!r} is not an edge type")
        population, sample = _count(totals.get(stratum)), _count(plan.get(stratum))
        if population is None or sample is None:
            problems.append(f"{item}: stratum {stratum!r} needs whole numbers in plan and stratum_totals")
            continue
        a, b = pair["claim_a"], pair["claim_b"]
        blinded.append({
            "item": item, "system_type": baseline.upper(), "claim_a": a["text"],
            "claim_b": b["text"],
            "papers_a_to_b": files.DIRECTED_PAPERS.format(a=a["paper"], b=b["paper"]),
        })
        keys.append({
            "item": item, "edge_id": "", "claim_a_id": a.get("id") or f"{item}:a",
            "claim_b_id": b.get("id") or f"{item}:b", "system_outcome": baseline.lower(),
            "strength": pair.get("baseline_strength"), "cosine": "", "band": "",
            "stratum": baseline.lower(), "stratum_population": population,
            "stratum_sample": sample,
        })
    if problems:
        raise DevKeysError(problems)
    counted = Counter(str(p.get("stratum")) for p in data.get("pairs") or [])
    warnings = [
        f"stratum {s}: {counted[s]} items, sampling.plan says {plan[s]}"
        for s in sorted(plan) if counted[s] != plan[s]
    ]
    return blinded, keys, warnings


def write_dev_keys(dev_path: Path, out_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Write the edge sample, its key and sample_manifest.json; return the manifest and warnings."""
    data = json.loads(dev_path.read_text(encoding="utf-8"))
    blinded, keys, warnings = build(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    files.write_sample(out_dir, files.EDGES_SAMPLE, blinded, keys)
    strata: dict[str, dict[str, int]] = {}
    for key in keys:
        entry = strata.setdefault(
            key["stratum"], {"population": int(key["stratum_population"]), "sample": 0}
        )
        entry["sample"] += 1
    manifest = {
        "source": "dev",
        "dev_set": str(dev_path),
        "name": data.get("name"),
        "seed": (data.get("sampling") or {}).get("seed"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": {files.EDGES_SAMPLE: {
            "population": sum(s["population"] for s in strata.values()),
            "sample": len(keys),
            "strata": dict(sorted(strata.items())),
        }},
    }
    (out_dir / files.SAMPLE_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest, warnings


def out_dir_allowed(out_dir: Path) -> bool:
    """Outside the repository, or under one of its gitignored runs/ and scratch/ folders."""
    resolved = out_dir.resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        return True
    return any(resolved.is_relative_to(PROJECT_ROOT / name) for name in IGNORED_DIRS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev", type=Path, default=DEFAULT_SET)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not out_dir_allowed(args.out):
        print("--out holds dev set text: use a folder under runs/ or scratch/, or outside the repo")
        return 2
    try:
        manifest, warnings = write_dev_keys(args.dev, args.out)
    except DevKeysError as exc:
        print(f"Cannot write dev keys, {len(exc.problems)} problems:")
        print("\n".join(f"- {p}" for p in exc.problems))
        return 2
    print("\n".join(size_lines(manifest)))
    for warning in warnings:
        print(f"Warning: {warning}")
    print(f"Wrote {files.EDGES_SAMPLE}, {files.key_name(files.EDGES_SAMPLE)} and "
          f"{files.SAMPLE_MANIFEST} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
