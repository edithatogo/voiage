"""Experimental bounded-outcome partial identification with exact fractions."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

from voiage._runtime import compute_manski_bounds

from .paired_draws import _arrow_table

if TYPE_CHECKING:
    import polars as pl
    import pyarrow as pa

type ManskiFrame = pa.Table | pl.DataFrame


def manski_bounds(
    parameters: ManskiFrame,
    *,
    outcome_unit: str,
    protected: bool,
    public_promotion_hold: bool,
    assume_mtr: Literal["nonnegative", "nonpositive"] | None = None,
    assume_mts: bool = False,
) -> dict[str, object]:
    """Calculate exact Manski bounds from a seven-row rational parameter table.

    The string columns `parameter_id`, `numerator` and `denominator` represent
    reduced fractions with positive denominators. Rows, in order, name
    `y_treated_obs`, `y_control_obs`, `treated_share`, `y_min`, `y_max`,
    `p_missing_treated` and `p_missing_control`. Nulls, floating values,
    duplicate names, reordered rows and noncanonical fractions are rejected.
    Convert decimal inputs deliberately, for example with `Fraction(str(x))`;
    this contract never silently converts binary64 values to decimal fractions.

    Outcome means and support share `outcome_unit`; treatment and missingness
    shares are dimensionless. Both treatment groups must be present and have
    some observed outcomes. Incompatible MTR/MTS assumptions produce an explicit
    status with null tightened bounds, never a tolerance-adjusted empty set.

    Protected inputs are refused. The caller's publication hold is preserved;
    this numerical method never grants scientific or publication acceptance.
    Source manifests and their governance remain the receiving application's
    responsibility. Only Arrow tables and Polars frames enter this boundary.
    """
    if any(
        type(flag) is not bool
        for flag in (protected, public_promotion_hold, assume_mts)
    ):
        raise TypeError("Protected, publication-hold and MTS flags must be booleans")
    table = _arrow_table(parameters)
    if table.column_names != ["parameter_id", "numerator", "denominator"]:
        raise ValueError("Manski inputs require the three ordered fraction columns")
    request = {
        "schema_version": 1,
        "outcome_unit": outcome_unit,
        "protected": protected,
        "public_promotion_hold": public_promotion_hold,
        "parameters": table.to_pylist(),
        "assume_mtr": assume_mtr,
        "assume_mts": assume_mts,
    }
    result = compute_manski_bounds(json.dumps(request, allow_nan=False))
    if (
        result.get("schema_version") != 1
        or result.get("method") != "manski_four_conditional_means_v1"
        or result.get("precision") != "exact_rational"
        or result.get("protected") is not False
        or result.get("public_promotion_hold") is not public_promotion_hold
        or result.get("publication_authorised") is not False
        or result.get("scientific_acceptance") is not False
    ):
        raise RuntimeError("The native Manski result uses an incompatible contract")
    return result
