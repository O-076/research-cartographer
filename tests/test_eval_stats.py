"""Evaluation statistics against hand-computed values (z = 1.96, z^2 = 3.8416)."""

import pytest

from src.eval.stats import (
    Stratum,
    cohen_kappa,
    estimated_count,
    raw_agreement,
    shifted,
    stratified_share,
    wilson,
)


def test_wilson_eight_of_ten():
    # c = (8 + 1.9208) / 13.8416 = 0.716739
    # w = 1.96 * sqrt(8 * 2 / 10 + 0.9604) / 13.8416 = 1.96 * 1.600125 / 13.8416 = 0.226582
    low, high = wilson(8, 10)
    assert low == pytest.approx(0.490157, abs=1e-6)
    assert high == pytest.approx(0.943319, abs=1e-6)


def test_wilson_zero_of_twenty():
    # c = w = 1.9208 / 23.8416 = 0.080565, so [0, 0.161130]
    low, high = wilson(0, 20)
    assert low == 0.0
    assert high == pytest.approx(0.161130, abs=1e-6)


def test_wilson_needs_a_judged_item():
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_stratified_share_two_strata():
    # A: 18 of 20, N 100, Wilson [0.698961, 0.972135]; B: 5 of 10, N 10, Wilson [0.236590, 0.763410]
    # W = 100/110, 10/110; p = 0.909091 * 0.9 + 0.090909 * 0.5 = 95/110 = 0.863636
    # lower arm sqrt((0.909091 * 0.201039)^2 + (0.090909 * 0.263410)^2) = 0.184324
    # upper arm sqrt((0.909091 * 0.072135)^2 + (0.090909 * 0.263410)^2) = 0.069812
    est = stratified_share([Stratum("A", 18, 20, 100), Stratum("B", 5, 10, 10)])
    assert est.value == pytest.approx(95 / 110)
    assert est.low == pytest.approx(0.679312, abs=1e-6)
    assert est.high == pytest.approx(0.933448, abs=1e-6)
    assert est.left_out == ()


def test_one_stratum_is_the_wilson_interval():
    est = stratified_share([Stratum("only", 8, 10, 40)])
    assert est.value == pytest.approx(0.8)
    assert (est.low, est.high) == pytest.approx(wilson(8, 10))


def test_strata_without_judged_items_are_left_out():
    est = stratified_share([Stratum("A", 8, 10, 40), Stratum("B", 0, 0, 500)])
    assert est.value == pytest.approx(0.8)
    assert est.left_out == ("B",)
    assert stratified_share([Stratum("B", 0, 0, 5)]) is None


def test_missed_relation_estimate_over_three_bands():
    # bands (N, n, x): (300, 20, 0), (120, 20, 2), (40, 20, 6)
    # M = 300 * 0 + 120 * 0.1 + 40 * 0.3 = 24
    # Wilson: 0/20 [0, 0.161130]; 2/20 [0.027865, 0.301039]; 6/20 [0.145475, 0.518977]
    # lower = 24 - sqrt((120 * 0.072135)^2 + (40 * 0.154525)^2) = 24 - 10.636379 = 13.363621
    # upper = 24 + sqrt((300 * 0.161130)^2 + (120 * 0.201039)^2 + (40 * 0.218977)^2)
    #       = 24 + 54.730060 = 78.730060
    bands = [Stratum("b1", 0, 20, 300), Stratum("b2", 2, 20, 120), Stratum("b3", 6, 20, 40)]
    est = estimated_count(bands)
    assert est.value == pytest.approx(24.0)
    assert est.low == pytest.approx(13.363621, abs=1e-5)
    assert est.high == pytest.approx(78.730060, abs=1e-5)
    assert est.low <= est.value <= est.high


def test_missed_total_adds_the_exact_dropped_count():
    bands = [Stratum("b1", 0, 20, 300), Stratum("b2", 2, 20, 120), Stratum("b3", 6, 20, 40)]
    total = shifted(estimated_count(bands), 3)
    assert total.value == pytest.approx(27.0)
    assert total.low == pytest.approx(16.363621, abs=1e-5)
    assert total.high == pytest.approx(81.730060, abs=1e-5)


def test_estimated_count_is_clipped_to_the_population():
    est = estimated_count([Stratum("all", 20, 20, 30)])
    assert est.value == pytest.approx(30.0)
    assert est.high == pytest.approx(30.0)


def test_cohen_kappa_two_labels():
    # p_o = 8/10; judge A 6 Y 4 N, judge B 6 Y 4 N; p_e = 0.36 + 0.16 = 0.52
    # kappa = (0.8 - 0.52) / 0.48 = 7/12
    a = list("YYYYYYNNNN")
    b = list("YYYYYNNNNY")
    assert raw_agreement(a, b) == pytest.approx(0.8)
    assert cohen_kappa(a, b) == pytest.approx(7 / 12)


def test_cohen_kappa_full_disagreement():
    # p_o = 0, p_e = 0.25 + 0.25 = 0.5, kappa = -1
    assert cohen_kappa(["Y", "N"], ["N", "Y"]) == pytest.approx(-1.0)


def test_cohen_kappa_perfect_agreement():
    labels = ["Correct", "Wrong type", "Correct", "Unsure"]
    assert raw_agreement(labels, list(labels)) == 1.0
    assert cohen_kappa(labels, list(labels)) == pytest.approx(1.0)


def test_cohen_kappa_is_undefined_when_both_judges_use_one_label():
    labels = ["Correct"] * 5
    assert raw_agreement(labels, list(labels)) == 1.0
    assert cohen_kappa(labels, list(labels)) is None
