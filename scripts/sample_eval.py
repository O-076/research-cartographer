"""Draw blinded evaluation samples from a run export, with separate key files.

Usage:
    python scripts/sample_eval.py --export <export dir> --out <dir> [--seed 2026]
    python scripts/sample_eval.py --replay runs/<run_id>/replay_<label>.jsonl --out <dir>
                                  [--seed 2026]

Reads the files scripts/export_run.py wrote and writes, for the judges:

- claims_sample.csv: 20 claims per paper (every claim of a paper with fewer).
- edges_sample.csv: every edge when the run has at most 100, else at most 25
  per edge type. claim_a is the source claim, so the edge reads A to B.
- rejected_sample.csv: 20 pairs per cosine band from the compared pairs the
  model decided against (omitted, model_none, validation, strength_filter),
  over three equal-width bands between the lowest and highest cosine.
- cut_sample.csv: 30 pairs from candidates_cut.jsonl.
- contradictions_dropped.csv: every line of dropped_contradictions.jsonl,
  claim_a being the Comparator's source claim.

and, for scoring only, key_<file>.csv per file (ids, system outcome,
strength, cosine, band, stratum with its population and sample size) plus
sample_manifest.json. Blinded files carry no system reason or strength.
Pairs dropped by the contradiction check are judged in the dropped file;
batch_failed and budget_skipped pairs are never sampled and only counted.

``--replay`` writes edges_sample.csv and its key for the edges of a replay
file instead, with the same rule as for a run's edges.

Makes no model, Neo4j or network calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.comparator import (  # noqa: E402
    CANDIDATES_CUT_FILE,
    COMPARED_PAIRS_FILE,
    DROPPED_CONTRADICTIONS_FILE,
    UNTITLED,
)
from src.agents.pair_outcomes import (  # noqa: E402
    BATCH_FAILED,
    BUDGET_SKIPPED,
    DROPPED_BY_CHECK,
    MODEL_NONE,
    OMITTED,
    STRENGTH_FILTER,
    VALIDATION,
)
from src.core.ledger import MANIFEST_FILE  # noqa: E402
from src.eval import files  # noqa: E402
from src.eval.export import EDGE_TYPES, pair_key  # noqa: E402
from src.eval.sampling import (  # noqa: E402
    DEFAULT_SEED,
    Drawn,
    SampleError,
    band_edges,
    band_index,
    band_label,
    draw,
    numbered,
    stratum_sizes,
)

CLAIMS_PER_PAPER = 20
EDGES_ALL_LIMIT = 100
EDGES_PER_TYPE = 25
REJECTED_PER_BAND = 20
CUT_SAMPLE_SIZE = 30
REJECTED_OUTCOMES = (OMITTED, MODEL_NONE, VALIDATION, STRENGTH_FILTER)
NEVER_SAMPLED = (BATCH_FAILED, BUDGET_SKIPPED)
ALL = "all"

Sampled = tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]


def _title(value: str | None) -> str:
    return value or UNTITLED


def _key(item: str, d: Drawn, **fields: Any) -> dict[str, Any]:
    return {
        "item": item, **fields, "stratum": d.stratum,
        "stratum_population": d.population, "stratum_sample": d.sample,
    }


def dedupe_pairs(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep the first row of each unordered claim pair; return rows and the repeat count."""
    seen: set[frozenset[str]] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        key = pair_key(row["claim_a_id"], row["claim_b_id"])
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept, len(rows) - len(kept)


def sample_claims(claims: list[dict[str, Any]], seed: int) -> Sampled:
    """claims_sample.csv: up to 20 claims per paper."""
    strata: dict[str, list[dict[str, Any]]] = {}
    for claim in claims:
        strata.setdefault(claim["paper_id"], []).append(claim)
    drawn = draw(strata, CLAIMS_PER_PAPER, seed, lambda c: c["id"])
    blinded, keys = [], []
    for item, d in numbered(drawn, files.SAMPLE_PREFIX[files.CLAIMS_SAMPLE]):
        c = d.row
        blinded.append({
            "item": item, "paper": _title(c["paper_title"]), "claim": c["text"],
            "quote": c["quote"], "quote_verified": c["quote_verified"],
        })
        keys.append(_key(
            item, d, claim_id=c["id"], paper_id=c["paper_id"], paper=_title(c["paper_title"]),
            system_outcome=c["kind"], quote_verified=c["quote_verified"], section=c["section"],
        ))
    return blinded, keys, stratum_sizes(strata, drawn)


def sample_edges(edges: list[dict[str, Any]], seed: int) -> Sampled:
    """edges_sample.csv: every edge up to 100, else at most 25 per type.

    ``edges`` rows carry edge_id, type, source and target claim ids, texts
    and paper titles, strength and cosine.
    """
    strata: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        strata.setdefault(edge["type"], []).append(edge)
    cap = None if len(edges) <= EDGES_ALL_LIMIT else EDGES_PER_TYPE
    drawn = draw(
        strata, cap, seed, lambda e: (e["source_claim_id"], e["target_claim_id"], e["edge_id"])
    )
    blinded, keys = [], []
    for item, d in numbered(drawn, files.SAMPLE_PREFIX[files.EDGES_SAMPLE]):
        e = d.row
        blinded.append({
            "item": item, "system_type": e["type"].upper(),
            "claim_a": e["source_text"], "claim_b": e["target_text"],
            "papers_a_to_b": files.DIRECTED_PAPERS.format(
                a=_title(e["source_title"]), b=_title(e["target_title"])
            ),
        })
        keys.append(_key(
            item, d, edge_id=e["edge_id"], claim_a_id=e["source_claim_id"],
            claim_b_id=e["target_claim_id"], system_outcome=e["type"], strength=e["strength"],
            cosine=e["cosine"], band="",
        ))
    return blinded, keys, stratum_sizes(strata, drawn)


def _pair_blinded(item: str, a_text: str, b_text: str, a_title: str, b_title: str) -> dict:
    return {
        "item": item, "claim_a": a_text, "claim_b": b_text,
        "papers": files.PAIR_PAPERS.format(a=_title(a_title), b=_title(b_title)),
    }


def sample_rejected(compared: list[dict[str, Any]], seed: int) -> tuple[Sampled, list[float]]:
    """rejected_sample.csv: 20 per equal-width cosine band of the model-decided non-edges."""
    population = [r for r in compared if r.get("outcome") in REJECTED_OUTCOMES]
    no_cosine = [r for r in population if r.get("cosine") is None]
    if no_cosine:
        raise SampleError(
            f"{len(no_cosine)} rejected pairs have no cosine (compared_pairs.jsonl written by "
            "compare_pairs, not by a pipeline run); cosine bands need the pipeline's cosine"
        )
    edges = band_edges([float(r["cosine"]) for r in population])
    strata: dict[str, list[dict[str, Any]]] = {}
    for row in population:
        strata.setdefault(band_label(band_index(float(row["cosine"]), edges), edges), []).append(row)
    drawn = draw(strata, REJECTED_PER_BAND, seed, lambda r: (r["claim_a_id"], r["claim_b_id"]))
    blinded, keys = [], []
    for item, d in numbered(drawn, files.SAMPLE_PREFIX[files.REJECTED_SAMPLE]):
        r = d.row
        blinded.append(_pair_blinded(
            item, r["claim_a_text"], r["claim_b_text"], r["paper_a_title"], r["paper_b_title"]
        ))
        keys.append(_key(
            item, d, edge_id="", claim_a_id=r["claim_a_id"], claim_b_id=r["claim_b_id"],
            system_outcome=r["outcome"], strength=r.get("strength"), cosine=r["cosine"],
            band=d.stratum,
        ))
    return (blinded, keys, stratum_sizes(strata, drawn)), edges


def sample_cut(
    cut: list[dict[str, Any]],
    compared: list[dict[str, Any]],
    claims_by_id: dict[str, dict[str, Any]],
    seed: int,
) -> Sampled:
    """cut_sample.csv: 30 pairs from candidates_cut.jsonl, texts from claims.csv."""
    sent = {pair_key(r["claim_a_id"], r["claim_b_id"]) for r in compared}
    rows, _ = dedupe_pairs(cut)
    rows = [r for r in rows if pair_key(r["claim_a_id"], r["claim_b_id"]) not in sent]
    missing = sorted({
        cid for r in rows for cid in (r["claim_a_id"], r["claim_b_id"]) if cid not in claims_by_id
    })
    if missing:
        raise SampleError("cut pairs name claims missing from claims.csv: " + ", ".join(missing))
    strata = {ALL: rows} if rows else {}
    drawn = draw(strata, CUT_SAMPLE_SIZE, seed, lambda r: (r["claim_a_id"], r["claim_b_id"]))
    blinded, keys = [], []
    for item, d in numbered(drawn, files.SAMPLE_PREFIX[files.CUT_SAMPLE]):
        r = d.row
        a, b = claims_by_id[r["claim_a_id"]], claims_by_id[r["claim_b_id"]]
        blinded.append(_pair_blinded(item, a["text"], b["text"], a["paper_title"], b["paper_title"]))
        keys.append(_key(
            item, d, edge_id="", claim_a_id=r["claim_a_id"], claim_b_id=r["claim_b_id"],
            system_outcome=r.get("reason"), strength="", cosine=r.get("cosine"), band="",
        ))
    return blinded, keys, stratum_sizes(strata, drawn)


def sample_dropped(
    dropped: list[dict[str, Any]], compared: list[dict[str, Any]], seed: int
) -> Sampled:
    """contradictions_dropped.csv: every line, claim_a being the Comparator's source claim."""
    cosine = {pair_key(r["claim_a_id"], r["claim_b_id"]): r.get("cosine") for r in compared}
    strata = {ALL: list(dropped)} if dropped else {}
    drawn = draw(
        strata, None, seed,
        lambda r: (r["claim_a_id"], r["claim_b_id"], r.get("timestamp") or ""),
    )
    blinded, keys = [], []
    for item, d in numbered(drawn, files.SAMPLE_PREFIX[files.DROPPED_SAMPLE]):
        r = d.row
        a, b = ("a", "b") if r.get("comparator_direction") != "ba" else ("b", "a")
        blinded.append(_pair_blinded(
            item, r[f"claim_{a}_text"], r[f"claim_{b}_text"],
            r[f"paper_{a}_title"], r[f"paper_{b}_title"],
        ))
        keys.append(_key(
            item, d, edge_id="", claim_a_id=r[f"claim_{a}_id"], claim_b_id=r[f"claim_{b}_id"],
            system_outcome=r.get("drop"), strength=r.get("comparator_strength"),
            cosine=cosine.get(pair_key(r["claim_a_id"], r["claim_b_id"])), band="",
        ))
    return blinded, keys, stratum_sizes(strata, drawn)


def export_edges(edge_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """edges.csv rows in the shape sample_edges reads."""
    return [
        {
            "edge_id": e["id"], "type": e["type"],
            "source_claim_id": e["source_claim_id"], "target_claim_id": e["target_claim_id"],
            "source_text": e["source_text"], "target_text": e["target_text"],
            "source_title": e["source_paper_title"], "target_title": e["target_paper_title"],
            "strength": e["strength"], "cosine": e["cosine"],
        }
        for e in edge_rows
    ]


def replay_edges(replay_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Edges of a replay file (outcome is an edge type) in the shape sample_edges reads."""
    edges = []
    for r in replay_rows:
        if r.get("outcome") not in EDGE_TYPES:
            continue
        s, t = ("a", "b") if r.get("direction") != "ba" else ("b", "a")
        edges.append({
            "edge_id": "", "type": r["outcome"],
            "source_claim_id": r[f"claim_{s}_id"], "target_claim_id": r[f"claim_{t}_id"],
            "source_text": r[f"claim_{s}_text"], "target_text": r[f"claim_{t}_text"],
            "source_title": r[f"paper_{s}_title"], "target_title": r[f"paper_{t}_title"],
            "strength": r.get("strength"), "cosine": r.get("cosine"),
        })
    return edges


def _write_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    (out_dir / files.SAMPLE_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def run_sampling(export_dir: Path, out_dir: Path, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Write every blinded file, key file and sample_manifest.json; return the manifest."""
    claims = files.read_csv(export_dir / files.CLAIMS_CSV)
    edges = files.read_csv(export_dir / files.EDGES_CSV)
    compared, repeats = dedupe_pairs(files.read_jsonl(export_dir / COMPARED_PAIRS_FILE))
    cut = files.read_jsonl(export_dir / CANDIDATES_CUT_FILE)
    dropped = files.read_jsonl(export_dir / DROPPED_CONTRADICTIONS_FILE)
    run_manifest_path = export_dir / MANIFEST_FILE
    run_manifest = (
        json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if run_manifest_path.is_file() else {}
    )

    rejected, bands = sample_rejected(compared, seed)
    samples = {
        files.CLAIMS_SAMPLE: sample_claims(claims, seed),
        files.EDGES_SAMPLE: sample_edges(export_edges(edges), seed),
        files.REJECTED_SAMPLE: rejected,
        files.CUT_SAMPLE: sample_cut(cut, compared, {c["id"]: c for c in claims}, seed),
        files.DROPPED_SAMPLE: sample_dropped(dropped, compared, seed),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (blinded, keys, _) in samples.items():
        files.write_sample(out_dir, name, blinded, keys)
    outcomes = [r.get("outcome") for r in compared]
    manifest = {
        "source": "export",
        "seed": seed,
        "export_dir": str(export_dir.resolve()),
        "run_id": run_manifest.get("run_id"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": {name: sizes for name, (_, _, sizes) in samples.items()},
        "rejected_outcomes": list(REJECTED_OUTCOMES),
        "rejected_bands": bands,
        "judged_in_dropped": {DROPPED_BY_CHECK: outcomes.count(DROPPED_BY_CHECK)},
        "never_sampled": {o: outcomes.count(o) for o in NEVER_SAMPLED},
        "repeated_compared_pairs": repeats,
    }
    _write_manifest(out_dir, manifest)
    return manifest


def run_replay_sampling(
    replay_path: Path, out_dir: Path, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    """Write edges_sample.csv and its key for a replay file's edges; return the manifest."""
    blinded, keys, sizes = sample_edges(replay_edges(files.read_jsonl(replay_path)), seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    files.write_sample(out_dir, files.EDGES_SAMPLE, blinded, keys)
    manifest = {
        "source": "replay",
        "seed": seed,
        "replay": str(replay_path.resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": {files.EDGES_SAMPLE: sizes},
    }
    _write_manifest(out_dir, manifest)
    return manifest


def size_lines(manifest: dict[str, Any]) -> list[str]:
    """Sample and population sizes per file and stratum."""
    lines = []
    for name, sizes in manifest["files"].items():
        lines.append(f"{name}: sample {sizes['sample']} of population {sizes['population']}")
        for stratum, s in sizes["strata"].items():
            lines.append(f"  {stratum}: {s['sample']} of {s['population']}")
    if "never_sampled" in manifest:
        lines.append(
            "never sampled: "
            + ", ".join(f"{k} {v}" for k, v in manifest["never_sampled"].items())
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export", type=Path, help="folder written by export_run.py")
    source.add_argument("--replay", type=Path, help="replay_<label>.jsonl from replay_pairs.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        if args.replay is not None:
            manifest = run_replay_sampling(args.replay, args.out, args.seed)
        else:
            manifest = run_sampling(args.export, args.out, args.seed)
    except (SampleError, FileNotFoundError) as exc:
        print(f"Cannot sample: {exc}")
        return 2
    print("\n".join(size_lines(manifest)))
    print(f"Wrote blinded files, key files and {files.SAMPLE_MANIFEST} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
