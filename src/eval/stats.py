"""Wilson intervals, their stratified combination, estimated counts and Cohen's kappa.

Formulas, with z = 1.96 for a 95 percent interval:

Wilson interval for x successes among n judged items::

    c = (x + z^2 / 2) / (n + z^2)
    w = z * sqrt(x * (n - x) / n + z^2 / 4) / (n + z^2)
    [L, U] = [c - w, c + w]

Stratified share over strata h with population N_h, n_h judged items and
x_h successes, p_h = x_h / n_h and Wilson interval [L_h, U_h]::

    W_h = N_h / sum(N)                 (the item weight N_h / n_h, normalized)
    p = sum(W_h * p_h)
    lower = p - sqrt(sum((W_h * (p_h - L_h))^2))
    upper = p + sqrt(sum((W_h * (U_h - p_h))^2))

clipped to [0, 1]. Each side of each stratum's Wilson interval is treated as
a normal margin and the margins are added in quadrature; with one stratum
this is the Wilson interval itself, and the interval always contains p.
An estimated count uses N_h in place of W_h and is clipped to [0, sum(N)].
Strata with no judged item are left out and reported.

No finite population correction is applied: the judged items are treated
as a sample of the system's outputs, including strata that were taken whole.

Cohen's kappa for two judges over the same items::

    kappa = (p_o - p_e) / (1 - p_e)

with p_o the share of items with the same label and p_e = sum over labels of
the product of the two judges' label shares. When p_e = 1 (both judges used
one and the same label for every item) kappa is undefined and None is
returned; report the raw agreement instead.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Z = 1.96


@dataclass(frozen=True, slots=True)
class Stratum:
    """Successes x_h among n_h judged items of a stratum with population N_h."""

    name: str
    successes: int
    judged: int
    population: int


@dataclass(frozen=True, slots=True)
class Estimate:
    """A point estimate with its 95 percent interval and the strata left out."""

    value: float
    low: float
    high: float
    left_out: tuple[str, ...] = ()


def wilson(successes: int, judged: int, z: float = Z) -> tuple[float, float]:
    """Wilson score interval (L, U) for ``successes`` among ``judged`` > 0 items."""
    if judged <= 0:
        raise ValueError("Wilson interval needs at least one judged item")
    denominator = judged + z * z
    center = (successes + z * z / 2) / denominator
    half = z * math.sqrt(successes * (judged - successes) / judged + z * z / 4) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _combine(
    strata: Sequence[Stratum], weight: Callable[[Stratum, int], float], ceiling: Callable[[int], float]
) -> Estimate | None:
    used = [s for s in strata if s.judged > 0]
    left_out = tuple(s.name for s in strata if s.judged <= 0)
    if not used:
        return None
    total = sum(s.population for s in used)
    value = low_sq = high_sq = 0.0
    for s in used:
        share = s.successes / s.judged
        low, high = wilson(s.successes, s.judged)
        w = weight(s, total)
        value += w * share
        low_sq += (w * (share - low)) ** 2
        high_sq += (w * (high - share)) ** 2
    return Estimate(
        value,
        max(0.0, value - math.sqrt(low_sq)),
        min(ceiling(total), value + math.sqrt(high_sq)),
        left_out,
    )


def stratified_share(strata: Sequence[Stratum]) -> Estimate | None:
    """Population-weighted share over strata with its interval; None when nothing was judged."""
    return _combine(strata, lambda s, total: s.population / total, lambda total: 1.0)


def estimated_count(strata: Sequence[Stratum]) -> Estimate | None:
    """Estimated number of successes in the populations, sum(N_h * p_h), with its interval."""
    return _combine(strata, lambda s, total: float(s.population), float)


def share(successes: int, judged: int) -> Estimate | None:
    """A plain share with its Wilson interval; None when nothing was judged."""
    return stratified_share([Stratum("all", successes, judged, max(judged, 1))])


def shifted(estimate: Estimate, amount: float) -> Estimate:
    """The estimate plus an exactly known amount (point and both bounds)."""
    return Estimate(
        estimate.value + amount, estimate.low + amount, estimate.high + amount, estimate.left_out
    )


def raw_agreement(first: Sequence[str], second: Sequence[str]) -> float:
    """Share of items on which the two label lists agree."""
    if len(first) != len(second) or not first:
        raise ValueError("agreement needs two label lists of the same, non-zero length")
    return sum(a == b for a, b in zip(first, second)) / len(first)


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    """Cohen's kappa; None when chance agreement p_e is 1 (one shared label only)."""
    observed = raw_agreement(first, second)
    n = len(first)
    counts_a, counts_b = Counter(first), Counter(second)
    expected = sum(counts_a[label] * counts_b[label] for label in counts_a) / (n * n)
    if math.isclose(expected, 1.0):
        return None
    return (observed - expected) / (1 - expected)
