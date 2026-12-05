"""Structural VOI contracts recovered from an earlier test set."""

lazy from collections.abc import Callable

import numpy as np
import pytest

from voiage.exceptions import InputError
from voiage.methods.structural import structural_evpi, structural_evppi
from voiage.schema import ParameterSet, ValueArray


def _evaluator(values: list[list[float]]) -> Callable[[ParameterSet], ValueArray]:
    """Return fixed net benefits so both information calculations see the same input."""
    array = np.asarray(values, dtype=float)
    names = [f"Strategy {index}" for index in range(array.shape[1])]

    def evaluate(_sample: ParameterSet) -> ValueArray:
        return ValueArray.from_numpy(array, names)

    return evaluate


def _samples() -> list[ParameterSet]:
    return [
        ParameterSet.from_numpy_or_dict({"parameter": np.array([1.0, 2.0])}),
        ParameterSet.from_numpy_or_dict({"parameter": np.array([3.0, 4.0])}),
    ]


def test_learning_all_structures_matches_structural_evpi() -> None:
    evaluators = [
        _evaluator([[10.0, 5.0], [8.0, 7.0]]),
        _evaluator([[6.0, 9.0], [7.0, 8.0]]),
    ]
    probabilities = [0.6, 0.4]
    samples = _samples()

    evpi = structural_evpi(evaluators, probabilities, samples)
    evppi = structural_evppi(evaluators, probabilities, samples, [0, 1])

    # Weighted perfect value is 8.8; the best pooled strategy has value 8.0.
    assert evpi == pytest.approx(0.8, rel=0.0, abs=1e-10)
    assert evppi == pytest.approx(evpi, rel=0.0, abs=1e-10)


@pytest.mark.parametrize("partial", [False, True], ids=["evpi", "evppi"])
def test_structures_reject_mismatched_strategy_counts(partial: bool) -> None:
    evaluators = [
        _evaluator([[10.0, 5.0], [8.0, 7.0]]),
        _evaluator([[6.0, 9.0, 11.0], [7.0, 8.0, 12.0]]),
    ]

    def invoke() -> None:
        if partial:
            structural_evppi(evaluators, [0.6, 0.4], _samples(), [0])
        else:
            structural_evpi(evaluators, [0.6, 0.4], _samples())

    with pytest.raises(InputError, match="same number of decision strategies"):
        invoke()


def test_partial_information_rejects_mismatched_sample_counts() -> None:
    evaluators = [
        _evaluator([[10.0, 5.0], [8.0, 7.0]]),
        _evaluator([[6.0, 9.0], [7.0, 8.0]]),
    ]
    with pytest.raises(InputError, match="same length"):
        structural_evppi(evaluators, [0.6, 0.4], _samples()[:1], [0])


def test_partial_information_without_selected_structures_is_zero() -> None:
    evaluators = [
        _evaluator([[10.0, 5.0], [8.0, 7.0]]),
        _evaluator([[6.0, 9.0], [7.0, 8.0]]),
    ]
    assert structural_evppi([], [], [], []) == 0.0
    assert structural_evppi(evaluators, [0.6, 0.4], _samples(), []) == 0.0


@pytest.mark.parametrize("partial", [False, True], ids=["evpi", "evppi"])
def test_population_scaling_requires_population(partial: bool) -> None:
    evaluators = [
        _evaluator([[10.0, 5.0], [8.0, 7.0]]),
        _evaluator([[6.0, 9.0], [7.0, 8.0]]),
    ]

    def invoke() -> None:
        if partial:
            structural_evppi(evaluators, [0.6, 0.4], _samples(), [0], time_horizon=10)
        else:
            structural_evpi(evaluators, [0.6, 0.4], _samples(), time_horizon=10)

    with pytest.raises(InputError, match="population.*time_horizon"):
        invoke()
