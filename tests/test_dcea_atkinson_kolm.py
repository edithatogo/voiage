"""Unit tests for Atkinson and Kolm EDEH DCEA metrics."""

from __future__ import annotations

import math

import pytest

from voiage.exceptions import InputError
from voiage.methods import dcea_atkinson_kolm


def test_uniform_distribution_zero_inequality() -> None:
    res = dcea_atkinson_kolm(
        [10.0, 10.0, 10.0],
        [12.0, 12.0, 12.0],
        atkinson_epsilon=1.5,
        kolm_alpha=0.5,
    )
    assert math.isclose(res.baseline.atkinson_edeh, 10.0, rel_tol=1e-12)
    assert math.isclose(res.baseline.kolm_edeh, 10.0, rel_tol=1e-12)
    assert math.isclose(res.baseline.atkinson_inequality_index, 0.0, abs_tol=1e-12)
    assert math.isclose(res.baseline.kolm_inequality_index, 0.0, abs_tol=1e-12)
    assert math.isclose(res.delta_mean_health, 2.0, rel_tol=1e-12)
    assert res.equity_efficiency_quadrant_atkinson == "neutral"


def test_atkinson_and_kolm_monotone_in_aversion() -> None:
    base = [2.0, 8.0]
    interv = [4.0, 9.0]
    low = dcea_atkinson_kolm(base, interv, atkinson_epsilon=0.0, kolm_alpha=0.0)
    mid = dcea_atkinson_kolm(base, interv, atkinson_epsilon=1.0, kolm_alpha=0.2)
    high = dcea_atkinson_kolm(base, interv, atkinson_epsilon=2.0, kolm_alpha=1.0)
    assert (
        low.baseline.atkinson_edeh
        > mid.baseline.atkinson_edeh
        > high.baseline.atkinson_edeh
    )
    assert low.baseline.kolm_edeh > mid.baseline.kolm_edeh > high.baseline.kolm_edeh
    assert mid.equity_efficiency_quadrant_atkinson == "win_win"
    assert mid.equity_efficiency_quadrant_kolm == "win_win"


def test_atkinson_stable_near_unit_aversion() -> None:
    uniform = dcea_atkinson_kolm(
        [10.0, 10.0],
        [10.0, 10.0],
        atkinson_epsilon=1.0 + 2e-12,
    )
    assert math.isclose(uniform.baseline.atkinson_edeh, 10.0, rel_tol=1e-12)
    assert math.isclose(uniform.baseline.atkinson_inequality_index, 0.0, abs_tol=1e-12)

    skewed = dcea_atkinson_kolm(
        [2.0, 8.0],
        [2.0, 8.0],
        atkinson_epsilon=1.0 + 2e-12,
    )
    assert math.isclose(skewed.baseline.atkinson_edeh, 4.0, rel_tol=1e-9)


def test_kolm_log_sum_exp_stability_large_alpha_and_zero_weight() -> None:
    res = dcea_atkinson_kolm([1.0, 100.0], [2.0, 100.0], kolm_alpha=50.0)
    assert math.isfinite(res.baseline.kolm_edeh)
    assert math.isclose(
        res.baseline.kolm_edeh, 1.0 + math.log(2.0) / 50.0, rel_tol=1e-9
    )

    zero_wt = dcea_atkinson_kolm(
        [1.0, 1000.0],
        [1.0, 1000.0],
        group_weights=[0.0, 1.0],
        kolm_alpha=1.0,
    )
    assert math.isclose(zero_wt.baseline.kolm_edeh, 1000.0, rel_tol=1e-12)
    assert math.isclose(zero_wt.baseline.atkinson_edeh, 1000.0, rel_tol=1e-12)

    near_zero = dcea_atkinson_kolm([2.0, 8.0], [4.0, 9.0], kolm_alpha=1e-12)
    assert near_zero.baseline.kolm_edeh <= near_zero.baseline.mean_health
    assert near_zero.baseline.kolm_inequality_index >= 0.0
    tiny = dcea_atkinson_kolm([2.0, 8.0], [4.0, 9.0], kolm_alpha=1e-18)
    assert math.isclose(tiny.baseline.kolm_edeh, 5.0, rel_tol=1e-12)


def test_quadrants_labels_and_to_dict() -> None:
    eq_tradeoff = dcea_atkinson_kolm(
        [1.0, 10.0],
        [4.0, 6.0],
        group_labels=["rural", "metro"],
        atkinson_epsilon=1.5,
        kolm_alpha=0.5,
    )
    assert eq_tradeoff.equity_efficiency_quadrant_atkinson == "equity_tradeoff"
    assert eq_tradeoff.to_dict()["group_labels"] == ["rural", "metro"]

    eff_tradeoff = dcea_atkinson_kolm(
        [4.0, 6.0],
        [1.0, 10.0],
        atkinson_epsilon=1.5,
        kolm_alpha=0.5,
    )
    assert eff_tradeoff.equity_efficiency_quadrant_atkinson == "efficiency_tradeoff"

    lose_lose = dcea_atkinson_kolm([5.0, 5.0], [1.0, 4.0], atkinson_epsilon=1.5)
    assert lose_lose.equity_efficiency_quadrant_atkinson == "lose_lose"


def test_rejects_invalid_inputs() -> None:
    with pytest.raises(InputError):
        dcea_atkinson_kolm([], [])
    with pytest.raises(InputError):
        dcea_atkinson_kolm([1.0, 2.0], [1.0, 2.0], group_labels=["only_one"])
    with pytest.raises(InputError):
        dcea_atkinson_kolm([True, 1.0], [1.0, 2.0])  # type: ignore[list-item]
    with pytest.raises(InputError):
        dcea_atkinson_kolm([float("nan"), 1.0], [1.0, 2.0])
    with pytest.raises(InputError):
        dcea_atkinson_kolm([0.0, 1.0], [1.0, 2.0], atkinson_epsilon=1.0)
    with pytest.raises(InputError):
        dcea_atkinson_kolm([1.0, 2.0], [1.0], atkinson_epsilon=1.0)
    with pytest.raises(InputError):
        dcea_atkinson_kolm([1.0, 2.0], [1.0, 2.0], atkinson_epsilon=-0.1)
    with pytest.raises(InputError):
        dcea_atkinson_kolm([1.0, 2.0], [1.0, 2.0], kolm_alpha=-0.1)
    with pytest.raises(InputError):
        dcea_atkinson_kolm([1.0, 2.0], [1.0, 2.0], quadrant_tolerance=-1.0)
    with pytest.raises(InputError):
        dcea_atkinson_kolm([1.0, 2.0], [1.0, 2.0], group_weights=[1.0])
    with pytest.raises(InputError):
        dcea_atkinson_kolm([1.0, 2.0], [1.0, 2.0], group_weights=[-1.0, 1.0])
    with pytest.raises(InputError):
        dcea_atkinson_kolm([1.0, 2.0], [1.0, 2.0], group_weights=[0.0, 0.0])
