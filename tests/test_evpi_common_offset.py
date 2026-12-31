"""Exact represented-input witnesses for EVPI-COMMON-OFFSET-1."""

from __future__ import annotations

from fractions import Fraction
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import pytest

from voiage.contracts.analysis import AnalysisSpec, NumericalPolicy
from voiage.contracts.kernel import run_evpi
from voiage.exceptions import InputError
from voiage.main_backends import NumpyBackend
from voiage.methods import EvidenceGateSpec, blocker_bounty_evppi
from voiage.methods.basic import evpi
from voiage.methods.blocker_bounty import (
    BlockerBountyResult,
    _cross_fitted_evppi_per_decision,
)


def _exact_evpi(nb: np.ndarray) -> float:
    # Construct from float, preserving its exact binary64 value, not its display.
    rows = [[Fraction(float(value)) for value in row] for row in nb]
    n = len(rows)
    return float(
        sum(max(row) for row in rows) / n
        - max(sum(row[j] for row in rows) / n for j in range(len(rows[0])))
    )


def _matrix(offsets: tuple[float, float], repeats: int) -> np.ndarray:
    left, right = offsets
    return np.tile([[left, left + 2.0], [right + 2.0, right]], (repeats, 1))


def _report(nb: np.ndarray) -> BlockerBountyResult:
    return blocker_bounty_evppi(
        nb_matrix=nb,
        strategy_names=[f"strategy-{j}" for j in range(nb.shape[1])],
        parameter_samples={"state": np.arange(len(nb)) % 2},
        gate_definitions=[EvidenceGateSpec("known-state", ("state",), 0.0, 1.0)],
        population=1.0,
        time_horizon_years=1.0,
        discount_rate=0.0,
    )


@pytest.mark.parametrize("repeats", [1, 10, 20, 100])
@pytest.mark.parametrize(
    "offsets", [(0.0, 0.0), (1e16, 1e16), (-1e16, -1e16), (1e16, -1e16)]
)
def test_native_evpi_common_offsets_match_exact_oracle(
    offsets: tuple[float, float], repeats: int
) -> None:
    nb = _matrix(offsets, repeats)
    assert _exact_evpi(nb) == 1.0
    assert evpi(nb) == 1.0
    assert NumpyBackend().evpi(nb) == 1.0
    result = run_evpi(
        nb,
        spec=AnalysisSpec(
            analysis_id="evpi-common-offset-v2",
            decision_problem_id="synthetic-two-state",
            method_family="evpi",
            method_contract_version="1.0.0",
            strategy_names=("left", "right"),
        ),
        policy=NumericalPolicy(backend_preference=("numpy",)),
    )
    assert result.payload.value == 1.0
    assert result.provenance.details["kernel_version"] == "1.1.0"


def test_native_numpy_boundary_promotes_represented_float32_values() -> None:
    values = np.array([[2**24, 2**24 + 2], [2**24 + 2, 2**24]], dtype=np.float32)
    assert NumpyBackend().evpi(values) == evpi(values) == _exact_evpi(values) == 1.0
    lost = np.array([[2**24, 2**24 + 1], [2**24 + 1, 2**24]], dtype=np.float32)
    assert NumpyBackend().evpi(lost) == evpi(lost) == _exact_evpi(lost) == 0.0


def test_native_scenario_retains_public_evpi_bits() -> None:
    values = np.array(
        [
            [0.0, 0.2, 0.1, 0.05],
            [0.0, -0.1, 0.3, 0.2],
            [0.0, 0.4, 0.0, 0.1],
            [0.0, 0.1, 0.2, 0.25],
        ]
    )
    result = run_evpi(
        values,
        spec=AnalysisSpec(
            analysis_id="evpi-scenario-v2",
            decision_problem_id="synthetic-tobac-regression",
            method_family="evpi",
            method_contract_version="1.0.0",
            strategy_names=("a", "b", "c", "d"),
        ),
        policy=NumericalPolicy(backend_preference=("numpy",)),
    )
    assert result.payload.value == evpi(values) == _exact_evpi(values) == 0.1375


@pytest.mark.parametrize("repeats", [10, 20, 100])
@pytest.mark.parametrize(
    "offsets", [(0.0, 0.0), (1e16, 1e16), (-1e16, -1e16), (1e16, -1e16)]
)
def test_cross_fitted_evppi_survives_common_state_offsets(
    offsets: tuple[float, float], repeats: int
) -> None:
    report = _report(_matrix(offsets, repeats))
    assert report.evpi_per_decision == 1.0
    assert report.blocker_bounty_table[0].evppi_per_decision == 1.0
    assert report.current_optimal_strategy == "strategy-0"


def test_raw_cross_fitted_gain_is_correct_before_evpi_cap() -> None:
    nb = _matrix((0.0, 0.0), 10)
    centered = nb - nb.max(axis=1, keepdims=True)
    raw = _cross_fitted_evppi_per_decision(
        centered,
        (np.arange(len(nb)) % 2)[:, None],
        current_optimal_index=0,
        evpi_per_decision=2.0,
        ridge=1e-6,
        n_folds=5,
    )
    assert raw == 1.0


def test_distant_dominated_action_does_not_set_regression_origin() -> None:
    nb = np.tile([[0.0, 1e16, 1e16 + 2], [0.0, 1e16 + 2, 1e16]], (10, 1))
    report = _report(nb)
    assert _exact_evpi(nb) == 1.0
    assert report.evpi_per_decision == 1.0
    assert report.blocker_bounty_table[0].evppi_per_decision == 1.0
    assert report.current_optimal_strategy == "strategy-1"


def test_optimum_uses_decision_differences_and_retains_first_exact_tie() -> None:
    better = _report(np.tile([[1e16, 1e16 + 2]], (20, 1)))
    assert better.current_optimal_strategy == "strategy-1"
    assert better.evpi_per_decision == 0.0
    tied = _report(np.tile([[1e16, 1e16], [-1e16, -1e16]], (10, 1)))
    assert tied.current_optimal_strategy == "strategy-0"
    assert tied.evpi_per_decision == 0.0


def test_oracle_and_native_use_represented_binary64_inputs() -> None:
    nb = np.tile([[10**16, 10**16 + 1], [10**16 + 1, 10**16]], (10, 1)).astype(float)
    assert _exact_evpi(nb) == 0.0
    assert evpi(nb) == 0.0
    assert _report(nb).evpi_per_decision == 0.0


@pytest.mark.parametrize("repeats", [1, 10, 100])
def test_native_evpi_retains_subnormal_means_when_support_is_repeated(
    repeats: int,
) -> None:
    unit = math.ulp(0.0)
    nb = np.tile([[0.0, 2 * unit], [2 * unit, 0.0]], (repeats, 1))
    assert _exact_evpi(nb) == unit
    assert evpi(nb) == unit


def test_native_evpi_preserves_finite_extreme_range() -> None:
    opposite = np.tile([[1e308, -1e308], [-1e308, 1e308]], (10, 1))
    assert _exact_evpi(opposite) == 1e308
    assert evpi(opposite) == 1e308
    scale = 0.75 * sys.float_info.max
    existing = np.array([[scale, 0.0], [0.5 * scale, scale]])
    assert evpi(existing) == _exact_evpi(existing)
    dominated = np.tile([[sys.float_info.max, -sys.float_info.max]], (20, 1))
    assert evpi(dominated) == 0.0


def test_native_evpi_refuses_unrepresentable_result() -> None:
    limit = sys.float_info.max
    nb = np.array([[limit if i == j else -limit for j in range(4)] for i in range(4)])
    with pytest.raises(InputError, match="non-finite"):
        evpi(nb)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_inputs_remain_refused(bad: float) -> None:
    with pytest.raises(InputError):
        evpi(np.array([[bad, 0.0], [0.0, 1.0]]))


def test_cross_fitted_regression_refuses_unrepresentable_decision_differences() -> None:
    nb = np.tile([[1e308, -1e308], [-1e308, 1e308]], (10, 1))
    with pytest.raises(InputError, match="finite numerical range"):
        _report(nb)


def test_cross_fitted_regression_preserves_large_finite_gains() -> None:
    gap = math.ldexp(1.0, 1018)
    half = gap / 2.0
    nb = np.tile([[-half, half], [half, -half]], (10, 1))
    # Balanced payoffs have zero strategy means and exact known-state value half.
    assert evpi(nb) == _exact_evpi(nb) == half
    report = _report(nb)
    assert report.evpi_per_decision == half
    assert report.blocker_bounty_table[0].evppi_per_decision == half


def test_cross_fitted_regression_refuses_nonfinite_predictions() -> None:
    gap = math.ldexp(1.0, 1022)
    half = gap / 2.0
    nb = np.tile([[-half, half], [half, -half]], (10, 1))
    assert evpi(nb) == _exact_evpi(nb) == half
    # Finite differences and means can still overflow the regression reduction.
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(
            InputError,
            match="Cross-fitted predictions exceed the finite numerical range",
        ),
    ):
        _report(nb)


def test_cross_fitted_regression_refuses_overflowing_gain_sum() -> None:
    gap = math.ldexp(7.0, 1018)
    half = gap / 2.0
    nb = np.tile([[-half, half], [half, -half]], (10, 1))
    assert evpi(nb) == _exact_evpi(nb) == half
    # Each fit sums eight losing observations; the final sum has ten positive
    # gains. Only that gain sum overflows, even though its exact mean is finite.
    with pytest.raises(
        InputError, match="Cross-fitted gains exceed the finite numerical range"
    ):
        _report(nb)


_FINITE_TRUTH = {
    "additive": {"x": 2.0, "z": 0.5, "noise": 0.0, "joint": 2.0},
    "interaction": {"x": 0.0, "z": 0.0, "noise": 0.0, "joint": 1.375},
}
_FINITE_BASELINE = json.loads(
    (
        Path(__file__).parent
        / "fixtures/evpi_common_offset/source_finite_family_v1.json"
    ).read_text()
)


def _finite_request(
    law: str, states: list[tuple[int, ...]], folds: int
) -> dict[str, Any]:
    return {
        "nb_matrix": [
            [0.0, 4 * x + z if law == "additive" else 3 * x * z + 0.25]
            for x, z, _ in states
        ],
        "strategy_names": ["A", "B"],
        "parameter_samples": {
            name: [float(state[i]) for state in states]
            for i, name in enumerate(("x", "z", "noise"))
        },
        "gate_definitions": [
            {
                "gate_id": key,
                "parameters": ["x", "z"] if key == "joint" else [key],
                "study_cost": 0.25,
                "expected_evppi_capture_fraction": 0.5,
            }
            for key in _FINITE_TRUTH[law]
        ],
        "population": 1.0,
        "time_horizon_years": 1.0,
        "discount_rate": 0.0,
        "n_folds": folds,
        "ridge": 1e-6,
    }


@pytest.mark.parametrize("law", list(_FINITE_TRUTH))
def test_retained_finite_quadrature_oracles(law: str) -> None:
    states = [state for state in product((-1, 1), repeat=3) for _ in range(5)]
    result = blocker_bounty_evppi(**_finite_request(law, states, 5))
    assert result.evpi_per_decision == _FINITE_TRUTH[law]["joint"]
    assert {
        row.gate_id: row.evppi_per_decision for row in result.blocker_bounty_table
    } == _FINITE_TRUTH[law]


@pytest.mark.parametrize("case", _FINITE_BASELINE["cases"])
def test_retained_finite_sample_family(case: dict[str, Any]) -> None:
    law = case["law"]
    index = list(_FINITE_TRUTH).index(law)
    rng = random.Random(20261224 + 100000 * index + case["seed"])  # noqa: S311 - frozen synthetic sample
    states = [tuple(rng.choice((-1, 1)) for _ in range(3)) for _ in range(case["n"])]
    order = list(range(case["n"]))
    if case["order"] == "shuffled":
        random.Random(78101 + case["seed"]).shuffle(order)  # noqa: S311 - paired synthetic order
    request = _finite_request(law, [states[i] for i in order], case["folds"])
    digest = hashlib.sha256(
        json.dumps(request, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    assert digest == case["input_sha256"]
    result = blocker_bounty_evppi(**request)
    expected = case["expected"]
    # Preserve the already declared finite-family tolerance; common-offset
    # and exact quadrature witnesses above require equality, not this bound.
    assert math.isclose(
        result.evpi_per_decision, expected["evpi"], rel_tol=0.0, abs_tol=1e-10
    )
    assert all(
        math.isclose(
            row.evppi_per_decision,
            expected["evppi"][row.gate_id],
            rel_tol=0.0,
            abs_tol=1e-10,
        )
        for row in result.blocker_bounty_table
    )
    assert [row.gate_id for row in result.blocker_bounty_table] == expected[
        "gate_order"
    ]
    assert result.top_blocker_gate_id == expected["top_gate"]
