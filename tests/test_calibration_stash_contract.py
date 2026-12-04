"""Calibration contracts recovered from an earlier Voiage test set."""

import numpy as np
import pytest

from voiage.exceptions import InputError
from voiage.methods.calibration import (
    sophisticated_calibration_modeler,
    voi_calibration,
)
from voiage.schema import ParameterSet, ValueArray


def _sample() -> ParameterSet:
    return ParameterSet.from_numpy_or_dict({"parameter": np.array([0.1, 0.2])})


def _constant_value(value: float) -> ValueArray:
    return ValueArray.from_numpy(
        np.array([[0.0, value], [0.0, value]]), ["Standard", "Treatment"]
    )


def test_partial_modeler_failure_uses_prior_then_continues() -> None:
    """A failed outer iteration contributes the prior value, then later calls run."""
    values: list[float | None] = [10.0, None, 13.0, 16.0]
    calls = 0

    def modeler(_samples: object, _design: object, _process: object) -> ValueArray:
        nonlocal calls
        value = values[calls]
        calls += 1
        if value is None:
            raise ValueError("simulated post-calibration failure")
        return _constant_value(value)

    result = voi_calibration(modeler, _sample(), {}, {}, n_outer_loops=3)

    # The three outer values are 10 (prior fallback), 13 and 16; their mean
    # exceeds the prior value 10 by exactly 3.
    assert calls == 4
    assert result == pytest.approx(3.0)


def test_negative_discount_rate_is_rejected() -> None:
    def modeler(_samples: object, _design: object, _process: object) -> ValueArray:
        return _constant_value(10.0)

    with pytest.raises(InputError, match="Discount rate must be between 0 and 1"):
        voi_calibration(
            modeler,
            _sample(),
            {},
            {},
            population=100,
            time_horizon=2,
            discount_rate=-0.1,
            n_outer_loops=1,
        )


def test_calibration_targets_produce_finite_and_distinct_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use fixed random draws to check the old alternative-target case."""

    def fixed_normal(loc: float, _scale: float, size: int) -> np.ndarray:
        return np.full(size, loc)

    monkeypatch.setattr(np.random, "normal", fixed_normal)
    samples = ParameterSet.from_numpy_or_dict(
        {
            "effectiveness": np.array([0.6, 0.8]),
            "cost": np.array([4500.0, 5000.0]),
            "utility": np.array([0.7, 0.8]),
        }
    )
    low = sophisticated_calibration_modeler(
        samples,
        {},
        {"calibration_targets": {"target_effectiveness": 0.65, "target_cost": 4700}},
    ).numpy_values
    high = sophisticated_calibration_modeler(
        samples,
        {},
        {"calibration_targets": {"target_effectiveness": 0.75, "target_cost": 4800}},
    ).numpy_values

    assert low.shape == high.shape == (2, 2)
    assert np.all(np.isfinite(low))
    assert np.all(np.isfinite(high))
    # A 0.1 effectiveness change contributes 1000 to treatment net benefit;
    # the 100 cost change contributes -2 and -6 to the two strategies.
    np.testing.assert_allclose(
        high - low, [[-2.0, 994.0], [-2.0, 994.0]], rtol=0, atol=1e-8
    )
