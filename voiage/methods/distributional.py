"""Distributional and equity-weighted VOI calculations."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from voiage.config import DEFAULT_DTYPE
from voiage.exceptions import raise_input_error
from voiage.methods._subgroups import _bin_numeric_subgroups, _validate_subgroup_inputs
from voiage.reporting import build_cheers_reporting
lazy from voiage.schema import ValueArray


@dataclass(frozen=True)
class DistributionalEquityResult:
    """Structured distributional and equity-weighted VOI result."""

    value: float
    subgroup_labels: list[str]
    subgroup_weights: np.ndarray
    equity_weights: np.ndarray
    subgroup_optimal_strategy_indices: np.ndarray
    subgroup_optimal_strategy_names: list[str]
    subgroup_expected_net_benefits: np.ndarray
    equity_weighted_expected_net_benefits: np.ndarray
    overall_optimal_strategy_index: int
    overall_optimal_strategy_name: str
    social_welfare_optimal_strategy_index: int
    social_welfare_optimal_strategy_name: str
    social_welfare_value: float
    method_maturity: str
    diagnostics: dict[str, object]
    reporting: dict[str, object]


def _coerce_group_weights(
    labels: list[str],
    weights: np.ndarray | list[float] | dict[str, float] | None,
) -> np.ndarray:
    """Normalize subgroup weights."""
    if weights is None:
        return np.full(len(labels), 1.0 / len(labels), dtype=DEFAULT_DTYPE)

    if isinstance(weights, dict):
        missing = [label for label in labels if label not in weights]
        if missing:
            raise_input_error("`equity_weights` must include every subgroup label.")
        values = np.asarray(
            [float(weights[label]) for label in labels], dtype=DEFAULT_DTYPE
        )
    else:
        values = np.asarray(weights, dtype=DEFAULT_DTYPE)

    if values.ndim != 1 or len(values) != len(labels):
        raise_input_error("`equity_weights` must contain one value per subgroup.")
    if not np.all(np.isfinite(values)):
        raise_input_error("`equity_weights` must be finite.")
    if np.any(values < 0):
        raise_input_error("`equity_weights` must be non-negative.")

    total = float(np.sum(values))
    if total <= 0:
        raise_input_error("`equity_weights` must sum to a positive value.")
    return values / total


def value_of_distributional_equity(
    value_array: ValueArray,
    subgroups: np.ndarray | list[Any],
    strategy_names: list[str] | None = None,
    equity_weights: np.ndarray | list[float] | dict[str, float] | None = None,
    n_bins: int | None = None,
) -> DistributionalEquityResult:
    r"""Calculate distributional and equity-weighted value of heterogeneity.

    Parameters
    ----------
    value_array : ValueArray
        2D net-benefit samples with shape ``(n_samples, n_strategies)``.
    subgroups : numpy.ndarray or list[Any]
        Subgroup label for each sample.
    strategy_names : list[str], optional
        Optional strategy labels.
    equity_weights : sequence or mapping, optional
        Non-negative subgroup weights used for social-welfare summaries.
    n_bins : int, optional
        Number of quantile bins to use when ``subgroups`` is numeric.

    Returns
    -------
    DistributionalEquityResult
        Result containing subgroup-specific and equity-weighted summaries.

    Notes
    -----
    The subgroup-tailored value is computed from subgroup-specific optimal
    expected net benefits and compared with the single overall optimal
    strategy. Equity-weighted welfare is the weighted sum of subgroup mean net
    benefits:

    .. math::

       W_d = \sum_g w_g E[NB_{d,g}], \qquad
       \mathrm{VOH}_{eq} = \max\left(0,\sum_g p_g \max_d E[NB_{d,g}] - \max_d E[NB_d]\right).

    References
    ----------
    Cookson, R., Griffin, S., Norheim, O. F., & Culyer, A. J. (2021).
    Distributional cost-effectiveness analysis: Quantifying health equity
    impacts and trade-offs.
    Asaria, M., Griffin, S., & Cookson, R. (2016). Distributional cost
    effectiveness analysis: a tutorial.

    Examples
    --------
    >>> import numpy as np
    >>> from voiage.methods.distributional import value_of_distributional_equity
    >>> from voiage.schema import ValueArray
    >>> values = np.array([
    ...     [10.0, 8.0],
    ...     [11.0, 7.0],
    ...     [6.0, 12.0],
    ...     [5.0, 13.0],
    ... ])
    >>> result = value_of_distributional_equity(
    ...     ValueArray.from_numpy(values, ["A", "B"]),
    ...     subgroups=["low", "low", "high", "high"],
    ... )
    >>> result.social_welfare_value >= 0.0
    True
    """
    nb_values, subgroup_arr, final_strategy_names = _validate_subgroup_inputs(
        value_array,
        subgroups,
        strategy_names,
        method_name="Distributional VOI",
    )
    subgroup_arr = _bin_numeric_subgroups(subgroup_arr, n_bins)

    labels = [str(label) for label in np.unique(subgroup_arr)]
    subgroup_weights = np.empty(len(labels), dtype=DEFAULT_DTYPE)
    subgroup_optimal_indices = np.empty(len(labels), dtype=int)
    subgroup_expected = np.empty(len(labels), dtype=DEFAULT_DTYPE)
    subgroup_population_means = np.empty(
        (len(labels), nb_values.shape[1]), dtype=DEFAULT_DTYPE
    )

    for idx, label in enumerate(labels):
        mask = subgroup_arr == label
        subgroup_means = np.mean(nb_values[mask], axis=0)
        optimal_idx = int(np.argmax(subgroup_means))
        subgroup_weights[idx] = float(np.mean(mask))
        subgroup_optimal_indices[idx] = optimal_idx
        subgroup_expected[idx] = subgroup_means[optimal_idx]
        subgroup_population_means[idx] = subgroup_means

    equity_arr = _coerce_group_weights(labels, equity_weights)
    equity_weighted_expected_net_benefits = equity_arr @ subgroup_population_means

    overall_mean_nb = np.mean(nb_values, axis=0)
    overall_optimal_idx = int(np.argmax(overall_mean_nb))
    overall_enb = float(overall_mean_nb[overall_optimal_idx])

    social_welfare_idx = int(np.argmax(equity_weighted_expected_net_benefits))
    social_welfare_value = float(
        equity_weighted_expected_net_benefits[social_welfare_idx]
    )

    return DistributionalEquityResult(
        value=max(
            0.0, float(np.sum(subgroup_weights * subgroup_expected) - overall_enb)
        ),
        subgroup_labels=labels,
        subgroup_weights=subgroup_weights,
        equity_weights=equity_arr,
        subgroup_optimal_strategy_indices=subgroup_optimal_indices,
        subgroup_optimal_strategy_names=[
            final_strategy_names[int(idx)] for idx in subgroup_optimal_indices
        ],
        subgroup_expected_net_benefits=subgroup_expected,
        equity_weighted_expected_net_benefits=equity_weighted_expected_net_benefits,
        overall_optimal_strategy_index=overall_optimal_idx,
        overall_optimal_strategy_name=final_strategy_names[overall_optimal_idx],
        social_welfare_optimal_strategy_index=social_welfare_idx,
        social_welfare_optimal_strategy_name=final_strategy_names[social_welfare_idx],
        social_welfare_value=social_welfare_value,
        method_maturity="experimental",
        diagnostics={
            "n_samples": int(nb_values.shape[0]),
            "n_strategies": int(nb_values.shape[1]),
            "n_subgroups": len(labels),
            "equity_weight_definition": (
                "Normalized subgroup weights used to summarize subgroup means"
            ),
        },
        reporting=build_cheers_reporting(
            analysis_type="value_of_distributional_equity",
            method_family="value_of_distributional_equity",
            method_maturity="experimental",
            diagnostics={
                "n_samples": int(nb_values.shape[0]),
                "n_strategies": int(nb_values.shape[1]),
                "n_subgroups": len(labels),
            },
        ),
    )
