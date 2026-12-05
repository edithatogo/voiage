"""Shared subgroup input validation and numeric binning."""

from typing import Any

import numpy as np

from voiage.config import DEFAULT_DTYPE
from voiage.exceptions import raise_input_error
from voiage.schema import ValueArray


def _validate_subgroup_inputs(
    value_array: ValueArray,
    subgroups: np.ndarray | list[Any],
    strategy_names: list[str] | None,
    *,
    method_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Validate the net benefits, subgroup labels and strategy names."""
    if not isinstance(value_array, ValueArray):
        raise_input_error("`value_array` must be a ValueArray object.")

    nb_values = np.asarray(value_array.numpy_values, dtype=DEFAULT_DTYPE)
    if nb_values.ndim != 2:
        raise_input_error(
            f"{method_name} requires 2D net benefits (samples x strategies)."
        )
    if nb_values.shape[0] < 1 or nb_values.shape[1] < 1:
        raise_input_error("At least one sample and one strategy are required.")
    if not np.all(np.isfinite(nb_values)):
        raise_input_error("Net-benefit values must be finite.")

    subgroup_arr = np.asarray(subgroups)
    if subgroup_arr.ndim != 1:
        raise_input_error("`subgroups` must be a 1D array.")
    if len(subgroup_arr) != nb_values.shape[0]:
        raise_input_error("`subgroups` length must match the number of samples.")

    final_strategy_names = strategy_names or value_array.strategy_names
    if len(final_strategy_names) != nb_values.shape[1]:
        raise_input_error(
            "`strategy_names` length must match the number of strategies."
        )

    return nb_values, subgroup_arr, final_strategy_names


def _bin_numeric_subgroups(subgroups: np.ndarray, n_bins: int | None) -> np.ndarray:
    """Use quantile bins for numeric subgroups when requested."""
    if n_bins is None:
        return subgroups
    if n_bins < 2:
        raise_input_error("`n_bins` must be at least 2.")
    if not np.issubdtype(subgroups.dtype, np.number):
        raise_input_error("`n_bins` can only be used with numeric subgroups.")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(subgroups.astype(float), quantiles))
    if len(edges) <= 2:
        return np.repeat("all", len(subgroups))

    bin_indices = np.digitize(subgroups, edges[1:-1], right=True)
    return np.asarray([f"bin_{idx + 1}" for idx in bin_indices])
