"""Value of Heterogeneity calculations."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from voiage import _runtime
from voiage.config import DEFAULT_DTYPE
from voiage.methods._subgroups import _bin_numeric_subgroups, _validate_subgroup_inputs
from voiage.reporting import build_cheers_reporting
lazy from voiage.schema import ValueArray


@dataclass(frozen=True)
class HeterogeneityResult:
    """Structured Value of Heterogeneity result.

    Attributes
    ----------
    value : float
        Value of tailoring decisions to subgroups.
    subgroup_labels : list[str]
        Unique subgroup labels in analysis order.
    subgroup_weights : numpy.ndarray
        Population weight for each subgroup.
    subgroup_optimal_strategy_indices : numpy.ndarray
        Optimal strategy index per subgroup.
    subgroup_optimal_strategy_names : list[str]
        Optimal strategy name per subgroup.
    subgroup_expected_net_benefits : numpy.ndarray
        Expected net benefit of the subgroup-optimal strategy.
    overall_optimal_strategy_index : int
        Optimal strategy index if a single decision is used for everyone.
    overall_optimal_strategy_name : str
        Name of the overall-optimal strategy.
    overall_expected_net_benefit : float
        Expected net benefit of the overall-optimal strategy.
    """

    value: float
    subgroup_labels: list[str]
    subgroup_weights: np.ndarray
    subgroup_optimal_strategy_indices: np.ndarray
    subgroup_optimal_strategy_names: list[str]
    subgroup_expected_net_benefits: np.ndarray
    overall_optimal_strategy_index: int
    overall_optimal_strategy_name: str
    overall_expected_net_benefit: float
    reporting: dict[str, object]


def value_of_heterogeneity(
    value_array: ValueArray,
    subgroups: np.ndarray | list[Any],
    strategy_names: list[str] | None = None,
    n_bins: int | None = None,
) -> HeterogeneityResult:
    r"""Calculate the value of tailoring decisions to subgroups.

    Parameters
    ----------
    value_array : ValueArray
        2D net-benefit samples with shape ``(n_samples, n_strategies)``.
    subgroups : numpy.ndarray or list[Any]
        Subgroup label for each sample.
    strategy_names : list[str], optional
        Optional strategy labels.
    n_bins : int, optional
        Number of quantile bins to use when ``subgroups`` is numeric.

    Returns
    -------
    HeterogeneityResult
        Result containing subgroup-specific and overall expected net benefits.

    Notes
    -----
    The reported value is the gain from allowing different optimal strategies
    in different subgroups rather than applying one strategy to everyone:

    .. math::

       \mathrm{VOH} = \max\left(0,\sum_g w_g \max_d E[NB_{d,g}] - \max_d E[NB_d]\right).

    References
    ----------
    Fenwick, E., Claxton, K., & Sculpher, M. (2001). Representing uncertainty:
    the cost-effectiveness acceptability curve, the cost-effectiveness
    acceptability frontier, and the value of heterogeneity.
    O'Cathain, A., et al. (2021). Equity and subgroup value in economic
    evaluation.

    Examples
    --------
    >>> import numpy as np
    >>> from voiage.methods.heterogeneity import value_of_heterogeneity
    >>> from voiage.schema import ValueArray
    >>> values = np.array([
    ...     [10.0, 8.0],
    ...     [11.0, 7.0],
    ...     [6.0, 12.0],
    ...     [5.0, 13.0],
    ... ])
    >>> result = value_of_heterogeneity(
    ...     ValueArray.from_numpy(values, ["A", "B"]),
    ...     subgroups=["low", "low", "high", "high"],
    ... )
    >>> result.value >= 0.0
    True
    """
    nb_values, subgroup_arr, final_strategy_names = _validate_subgroup_inputs(
        value_array,
        subgroups,
        strategy_names,
        method_name="Value of heterogeneity",
    )
    subgroup_arr = _bin_numeric_subgroups(subgroup_arr, n_bins)

    native = _runtime.compute_heterogeneity(
        nb_values.tolist(), labels_for_samples(subgroup_arr)
    )
    weights = np.asarray(native["subgroup_weights"], dtype=DEFAULT_DTYPE)
    optimal_indices = np.asarray(native["subgroup_optimal_strategy_indices"], dtype=int)
    subgroup_enb = np.asarray(
        native["subgroup_expected_net_benefits"], dtype=DEFAULT_DTYPE
    )
    overall_optimal_idx = int(native["overall_optimal_strategy_index"])
    overall_enb = float(native["overall_expected_net_benefit"])

    return HeterogeneityResult(
        value=float(native["value"]),
        subgroup_labels=list(native["subgroup_labels"]),
        subgroup_weights=weights,
        subgroup_optimal_strategy_indices=optimal_indices,
        subgroup_optimal_strategy_names=[
            final_strategy_names[int(idx)] for idx in optimal_indices
        ],
        subgroup_expected_net_benefits=subgroup_enb,
        overall_optimal_strategy_index=overall_optimal_idx,
        overall_optimal_strategy_name=final_strategy_names[overall_optimal_idx],
        overall_expected_net_benefit=overall_enb,
        reporting=build_cheers_reporting(
            analysis_type="value_of_heterogeneity",
            method_family="value_of_heterogeneity",
            method_maturity="stable",
            diagnostics={
                "n_samples": int(nb_values.shape[0]),
                "n_strategies": int(nb_values.shape[1]),
                "n_subgroups": len(native["subgroup_labels"]),
            },
        ),
    )


def labels_for_samples(subgroups: np.ndarray) -> list[str]:
    """Normalize subgroup labels while preserving sample order for Rust."""
    return [str(label) for label in subgroups]


def identify_optimal_subgroups(result: HeterogeneityResult) -> dict[str, str]:
    """Return the optimal strategy name for each subgroup.

    Parameters
    ----------
    result : HeterogeneityResult
        Result produced by :func:`value_of_heterogeneity`.

    Returns
    -------
    dict[str, str]
        Mapping from subgroup label to subgroup-optimal strategy name.

    Examples
    --------
    >>> import numpy as np
    >>> from voiage.methods.heterogeneity import identify_optimal_subgroups, value_of_heterogeneity
    >>> from voiage.schema import ValueArray
    >>> result = value_of_heterogeneity(
    ...     ValueArray.from_numpy(np.array([[10.0, 8.0], [6.0, 12.0]]), ["A", "B"]),
    ...     subgroups=["low", "high"],
    ... )
    >>> identify_optimal_subgroups(result)
    {'high': 'B', 'low': 'A'}
    """
    return dict(
        zip(
            result.subgroup_labels,
            result.subgroup_optimal_strategy_names,
            strict=True,
        )
    )
