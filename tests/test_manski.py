"""Exact known answers and typed interchange controls for bounded outcomes."""

from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from typing import cast

import jsonschema
import polars as pl
import pyarrow as pa
from pyarrow import ipc, parquet
import pytest

from voiage.exceptions import InputError


def _table(**changes: str) -> pa.Table:
    values = {
        "y_treated_obs": "3/4",
        "y_control_obs": "1/4",
        "treated_share": "1/2",
        "y_min": "0",
        "y_max": "1",
        "p_missing_treated": "0",
        "p_missing_control": "0",
    }
    values.update(changes)
    return pa.table(
        {
            "parameter_id": list(values),
            "numerator": [str(Fraction(value).numerator) for value in values.values()],
            "denominator": [
                str(Fraction(value).denominator) for value in values.values()
            ],
        }
    )


def _solve(
    table: pa.Table | pl.DataFrame | None = None, **options: object
) -> dict[str, object]:
    experimental = import_module("voiage.experimental")
    settings = {
        "outcome_unit": "outcome points",
        "protected": False,
        "public_promotion_hold": True,
    }
    settings.update(options)
    return cast(
        "dict[str, object]",
        experimental.manski_bounds(_table() if table is None else table, **settings),
    )


@pytest.mark.parametrize(
    ("direction", "mts", "expected"),
    [
        (None, False, [["-1", "4"], ["3", "4"]]),
        ("nonnegative", False, [["0", "1"], ["3", "4"]]),
        ("nonpositive", False, [["-1", "4"], ["0", "1"]]),
        (None, True, [["-1", "4"], ["1", "2"]]),
        ("nonnegative", True, [["0", "1"], ["1", "2"]]),
        ("nonpositive", True, [["-1", "4"], ["0", "1"]]),
    ],
)
def test_exact_known_answers(
    direction: str | None, mts: bool, expected: list[list[str]]
) -> None:
    result = _solve(assume_mtr=direction, assume_mts=mts)
    assert result["worst_case_bounds"] == [["-1", "4"], ["3", "4"]]
    assert result["worst_case_width"] == ["1", "1"]
    assert result["tightened_bounds"] == expected
    assert result["status"] == "feasible"


@pytest.mark.parametrize("offset", [0, 10**9, -(10**9)])
def test_decimal_precision_missingness_and_translation(offset: int) -> None:
    table = _table(
        y_treated_obs=str(Fraction(offset) + Fraction(1, 4)),
        y_control_obs=str(Fraction(offset) + Fraction(3, 8)),
        treated_share="0.2000000005",
        y_min=str(offset),
        y_max=str(offset + 1),
        p_missing_treated="0.2",
        p_missing_control="0.1",
    )
    result = _solve(table, assume_mtr="nonnegative", assume_mts=True)
    assert result["tightened_bounds"] == [["0", "1"], ["1", "16"]]
    assert result["tightened_width"] == ["1", "16"]
    assert result["treated_share"] == ["400000001", "2000000000"]
    assert result["missingness_shares"] == [["1", "5"], ["1", "10"]]
    assert result["public_promotion_hold"] is True
    assert result["publication_authorised"] is False
    assert result["scientific_acceptance"] is False
    assert result["suppressed_coerced_to_zero"] is False
    assert result["outcome_unit"] == "outcome points"


def test_near_contradiction_stays_incompatible_without_tolerance() -> None:
    table = _table(y_treated_obs="0.5", y_control_obs="0.5000000000001")
    result = _solve(table, assume_mtr="nonnegative", assume_mts=True)
    assert result["status"] == "incompatible_assumptions"
    assert result["tightened_bounds"] is None
    assert result["tightened_width"] is None
    singleton = _solve(
        _table(y_treated_obs="0.5", y_control_obs="0.5"),
        assume_mtr="nonnegative",
        assume_mts=True,
    )
    assert singleton["tightened_bounds"] == [["0", "1"], ["0", "1"]]


def test_arrow_ipc_and_parquet_independent_decoding_preserve_output_digest(
    tmp_path: Path,
) -> None:
    table = _table()
    path = tmp_path / "manski.arrow"
    with ipc.new_file(path, table.schema) as writer:
        writer.write_table(table)
    with ipc.open_file(path) as reader:
        restored = reader.read_all()
    independently_decoded = pl.read_ipc(path)
    parquet_path = tmp_path / "manski.parquet"
    parquet.write_table(table, parquet_path)
    result = _solve(restored)
    assert (
        result == _solve(independently_decoded) == _solve(pl.read_parquet(parquet_path))
    )
    payload = dict(result)
    digest = payload.pop("content_digest")
    # This response uses only strings, booleans, nulls and the safe integer 1.
    # Sorted compact JSON is therefore independently equivalent to its JCS form.
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert digest == sha256(canonical.encode()).hexdigest()


def test_protection_and_publication_decisions_are_not_inferred() -> None:
    with pytest.raises(InputError, match="Protected"):
        _solve(protected=True)
    result = _solve(public_promotion_hold=False)
    assert result["public_promotion_hold"] is False
    assert result["publication_authorised"] is False
    assert result["scientific_acceptance"] is False


@pytest.mark.parametrize(
    ("name", "value"),
    [("protected", 0), ("public_promotion_hold", "false"), ("assume_mts", 1)],
)
def test_flags_require_booleans(name: str, value: object) -> None:
    with pytest.raises(TypeError, match="must be booleans"):
        _solve(**{name: value})


def test_table_contract_refuses_extra_columns() -> None:
    table = _table().append_column("undeclared", pa.array(["x"] * 7))
    with pytest.raises(ValueError, match="ordered fraction columns"):
        _solve(table)


@pytest.mark.parametrize("value", [None, "0.75", "NaN", "+3", "03", "-0"])
def test_table_contract_refuses_nulls_and_noncanonical_numbers(
    value: str | None,
) -> None:
    table = _table()
    numbers = table.column("numerator").to_pylist()
    numbers[0] = value
    with pytest.raises(InputError):
        _solve(table.set_column(1, "numerator", pa.array(numbers)))


def test_native_schema_and_parameter_order_are_enforced() -> None:
    native = import_module("voiage._core")
    request = {
        "schema_version": 1,
        "outcome_unit": "outcome points",
        "protected": False,
        "public_promotion_hold": True,
        "parameters": _table().to_pylist(),
        "assume_mtr": None,
        "assume_mts": False,
    }
    schema = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "specs/partial-identification/v1/manski.schema.json"
        ).read_text()
    )
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(request)
    validator.validate(native.compute_manski_bounds(json.dumps(request)))
    validator.validate(
        _solve(
            _table(y_treated_obs="0.5", y_control_obs="0.5000000000001"),
            assume_mtr="nonnegative",
            assume_mts=True,
        )
    )
    for changes in [
        {"schema_version": 2},
        {"undeclared": True},
        {"protected": 0},
        {"assume_mtr": "positive"},
        {"outcome_unit": " points "},
        {"parameters": list(reversed(_table().to_pylist()))},
        {"parameters": _table().to_pylist()[:6]},
    ]:
        with pytest.raises(native.InputError):
            native.compute_manski_bounds(json.dumps(request | changes))


def test_adapter_refuses_incompatible_native_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = import_module("voiage.experimental.manski")
    monkeypatch.setattr(
        module, "compute_manski_bounds", lambda _: {"schema_version": 2}
    )
    with pytest.raises(RuntimeError, match="incompatible contract"):
        _solve()
