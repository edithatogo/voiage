"""Unit tests for Blocker-Bounty cross-fitted EVPPI and heuristic study ranking."""

from __future__ import annotations

import numpy as np
import pytest

from voiage.exceptions import InputError
from voiage.methods import EvidenceGateSpec, blocker_bounty_evppi


def test_blocker_bounty_ranking_and_evppi_bounds() -> None:
    rng = np.random.default_rng(42)
    n = 250
    theta_big = rng.normal(0.0, 1.0, size=n)
    theta_small = rng.normal(0.0, 1.0, size=n)
    nb_a = np.zeros(n)
    nb_b = 5.0 * theta_big + 0.1 * theta_small
    nb_matrix = np.column_stack([nb_a, nb_b])

    res = blocker_bounty_evppi(
        nb_matrix=nb_matrix,
        strategy_names=["A", "B"],
        parameter_samples={"big": theta_big, "small": theta_small},
        gate_definitions=[
            EvidenceGateSpec(
                "gate_small",
                ("small",),
                study_cost=1_000.0,
                expected_evppi_capture_fraction=0.5,
            ),
            EvidenceGateSpec(
                "gate_big",
                ("big",),
                study_cost=1_000.0,
                expected_evppi_capture_fraction=0.8,
            ),
        ],
        population=1_000.0,
        time_horizon_years=5.0,
        discount_rate=0.05,
    )
    assert res.top_blocker_gate_id == "gate_big"
    assert (
        res.value_estimation_method
        == "cross_fitted_polynomial_ridge_evppi_with_capture_fraction_heuristic"
    )
    for row in res.blocker_bounty_table:
        assert 0.0 <= row.evppi_per_decision <= res.evpi_per_decision + 1e-12
        assert row.heuristic_study_value_population <= row.evppi_population + 1e-12
    assert res.blocker_bounty_table[0].positive_heuristic_enbs is True


def test_cross_fitting_resists_independent_noise_and_rejects_saturation() -> None:
    rng = np.random.default_rng(7)
    n = 200
    noise = rng.normal(0.0, 1.0, size=n)
    nb_matrix = np.column_stack([np.zeros(n), rng.normal(0.0, 5.0, size=n)])

    res = blocker_bounty_evppi(
        nb_matrix=nb_matrix,
        strategy_names=["A", "B"],
        parameter_samples={"noise": noise},
        gate_definitions=[EvidenceGateSpec("g_noise", ("noise",), 0.0, 1.0)],
        population=100.0,
        time_horizon_years=1.0,
        discount_rate=0.0,
    )
    # Cross-fitted EVPPI for an independent noise parameter stays near zero.
    assert res.blocker_bounty_table[0].evppi_per_decision < 0.25 * res.evpi_per_decision

    # Too many parameters for sample count must fail instead of overfitting.
    many_params = {f"p{i}": rng.normal(size=20) for i in range(5)}
    with pytest.raises(InputError):
        blocker_bounty_evppi(
            nb_matrix=nb_matrix[:20],
            strategy_names=["A", "B"],
            parameter_samples=many_params,
            gate_definitions=[
                EvidenceGateSpec("g_sat", tuple(many_params.keys()), 0.0, 1.0)
            ],
            population=100.0,
            time_horizon_years=1.0,
        )


def test_single_strategy_zero_evpi_and_evppi() -> None:
    nb = [[1.0]] * 20
    res = blocker_bounty_evppi(
        nb_matrix=nb,
        strategy_names=["only"],
        parameter_samples={"x": [float(i) for i in range(20)]},
        gate_definitions=[
            {
                "gate_id": "g1",
                "parameters": ["x"],
                "study_cost": 100.0,
                "expected_evppi_capture_fraction": 0.5,
                "note": "extra_metadata",
            }
        ],
        population=100.0,
        time_horizon_years=3.0,
        discount_rate=0.0,
    )
    assert res.evpi_per_decision == 0.0
    assert res.annuity_factor == 3.0
    assert res.blocker_bounty_table[0].evppi_population == 0.0

    near_zero = blocker_bounty_evppi(
        nb_matrix=nb,
        strategy_names=["only"],
        parameter_samples={"x": [float(i) for i in range(20)]},
        gate_definitions=[
            {
                "gate_id": "g1",
                "parameters": ["x"],
                "study_cost": 100.0,
                "expected_evppi_capture_fraction": 0.5,
                "note": "extra_metadata",
            }
        ],
        population=100.0,
        time_horizon_years=5.0,
        discount_rate=1e-16,
    )
    assert abs(near_zero.annuity_factor - 5.0) < 1e-12
    assert near_zero.to_dict()["analysis_type"] == "blocker_bounty_voi"


def test_rejects_invalid_gate_and_matrix_inputs() -> None:
    nb = [[1.0, 2.0]] * 20
    params = {"x": [float(i) for i in range(20)]}
    for kwargs in (
        {"strategy_names": ["A", "A"]},
        {"n_folds": 1},
        {"nb_matrix": nb[:4], "parameter_samples": {"x": [0.0] * 4}},
        {"nb_matrix": [[float("nan"), 1.0]] * 20},
        {"parameter_samples": {"x": [0.0] * 5}},
        {"population": 0.0},
        {"time_horizon_years": 0.0},
        {"discount_rate": 1.5},
        {"ridge": 0.0},
        {"gate_definitions": []},
        {"gate_definitions": ["bad"]},
        {"gate_definitions": [{"gate_id": "g1"}]},
        {"gate_definitions": [{"gate_id": " ", "parameters": ["x"]}]},
        {"gate_definitions": [{"gate_id": "g1", "parameters": []}]},
        {"gate_definitions": [{"gate_id": "g1", "parameters": ["missing"]}]},
        {"gate_definitions": [{"gate_id": "g1", "parameter": "x", "study_cost": -1.0}]},
        {
            "gate_definitions": [
                {
                    "gate_id": "g1",
                    "parameters": ["x"],
                    "expected_evppi_capture_fraction": 1.5,
                }
            ]
        },
        {
            "gate_definitions": [
                EvidenceGateSpec("g1", ("x",), 10.0, 0.5),
                EvidenceGateSpec("g1", ("x",), 20.0, 0.5),
            ]
        },
        {"gate_definitions": [EvidenceGateSpec("g_nan", ("x",), float("nan"), 0.5)]},
        {"population": True},
    ):
        call: dict[str, object] = {
            "nb_matrix": nb,
            "strategy_names": ["A", "B"],
            "parameter_samples": params,
            "gate_definitions": [{"gate_id": "g1", "parameters": ["x"], "note": "ok"}],
            "population": 100.0,
            "time_horizon_years": 5.0,
        }
        call.update(kwargs)
        with pytest.raises(InputError):
            blocker_bounty_evppi(**call)  # type: ignore[arg-type]
