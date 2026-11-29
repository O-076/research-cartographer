"""Seeded stratified sampling and cosine bands for the blinded evaluation files.

Every sampled file gets a fresh ``random.Random(seed)``, so one file's sample
never depends on another file. Rows are sorted by a stable key before
sampling, so the result depends only on the seed and the population.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from src.eval.files import item_ids

DEFAULT_SEED = 2026
BAND_COUNT = 3


class SampleError(Exception):
    """The export cannot be sampled as specified (missing data or bad input)."""


@dataclass(frozen=True, slots=True)
class Drawn:
    """One sampled row with its stratum, the stratum's population and its sample size."""

    stratum: str
    row: dict[str, Any]
    population: int
    sample: int


def band_edges(values: list[float], count: int = BAND_COUNT) -> list[float]:
    """Return ``count + 1`` edges of equal-width bands over [min(values), max(values)]."""
    if not values:
        return []
    low, high = min(values), max(values)
    return [low + (high - low) * i / count for i in range(count)] + [high]


def band_index(value: float, edges: list[float]) -> int:
    """Band of ``value``: [e0, e1), [e1, e2), ..., with the top band closed at max."""
    last = len(edges) - 2
    for index in range(last):
        if value < edges[index + 1]:
            return index
    return last


def band_label(index: int, edges: list[float]) -> str:
    """Readable, sortable band name such as ``b1 [0.3512, 0.4498)``."""
    close = "]" if index == len(edges) - 2 else ")"
    return f"b{index + 1} [{edges[index]:.4f}, {edges[index + 1]:.4f}{close}"


def draw(
    strata: Mapping[str, list[dict[str, Any]]],
    cap: int | None,
    seed: int,
    sort_key: Callable[[dict[str, Any]], Any],
) -> list[Drawn]:
    """Sample up to ``cap`` rows per stratum (every row when None or fewer), then shuffle.

    Strata are visited in sorted order and rows sorted by ``sort_key`` before
    ``random.Random(seed).sample``; the combined list is shuffled with the
    same generator.
    """
    rng = random.Random(seed)
    drawn: list[Drawn] = []
    for stratum in sorted(strata):
        rows = sorted(strata[stratum], key=sort_key)
        chosen = rows if cap is None or len(rows) <= cap else rng.sample(rows, cap)
        drawn += [Drawn(stratum, row, len(rows), len(chosen)) for row in chosen]
    rng.shuffle(drawn)
    return drawn


def numbered(drawn: list[Drawn], prefix: str) -> list[tuple[str, Drawn]]:
    """Pair each drawn row with its item id in the shuffled order."""
    return list(zip(item_ids(prefix, len(drawn)), drawn))


def stratum_sizes(strata: Mapping[str, list[Any]], drawn: list[Drawn]) -> dict[str, Any]:
    """Population and sample size per stratum and in total, for the sample manifest."""
    sampled: dict[str, int] = {}
    for d in drawn:
        sampled[d.stratum] = sampled.get(d.stratum, 0) + 1
    return {
        "population": sum(len(rows) for rows in strata.values()),
        "sample": len(drawn),
        "strata": {
            s: {"population": len(strata[s]), "sample": sampled.get(s, 0)} for s in sorted(strata)
        },
    }
