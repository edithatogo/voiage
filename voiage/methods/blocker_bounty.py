"""Evidence-gate Blocker-Bounty cross-fitted EVPPI and heuristic study ranking.

Note: ``expected_evppi_capture_fraction`` scales EVPPI as a planning heuristic;
it is **not** a preposterior EVSI estimator and should not be confused with raw
parameter variance reduction. For formal preposterior EVSI from a sampling
likelihood model, use :func:`voiage.methods.sample_information.evsi`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from voiage import _runtime
from voiage.exceptions import raise_input_error

if TYPE_CHECKING:
    from collections.abc import Sequence

VALUE_ESTIMATION_METHOD = (
    "cross_fitted_polynomial_ridge_evppi_with_capture_fraction_heuristic"
)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise_input_error(f"`{name}` must be a finite numeric value.")
    result = float(value)
    if not math.isfinite(result):
        raise_input_error(f"`{name}` must be finite.")
    return result


def _annuity_factor(time_horizon: float, discount_rate: float) -> float:
    if time_horizon <= 0.0:
        raise_input_error("`time_horizon_years` must be positive.")
    if discount_rate < 0.0 or discount_rate > 1.0:
        raise_input_error("`discount_rate` must lie in [0, 1].")
    if discount_rate == 0.0:
        return time_horizon
    return -math.expm1(-time_horizon * math.log1p(discount_rate)) / discount_rate


def _polynomial_feature_count(n_params: int) -> int:
    return 1 + 2 * n_params + (n_params * (n_params - 1)) // 2


def _build_polynomial_design(
    param_matrix: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    n_samples, n_params = param_matrix.shape
    z = (param_matrix - means) / stds
    features = [np.ones((n_samples, 1), dtype=np.float64), z, z**2]
    features.extend(
        (z[:, i] * z[:, j])[:, None]
        for i in range(n_params)
        for j in range(i + 1, n_params)
    )
    return np.hstack(features)


def _cross_fitted_evppi_per_decision(
    nb_matrix: np.ndarray,
    param_matrix: np.ndarray,
    *,
    current_optimal_index: int,
    evpi_per_decision: float,
    ridge: float,
    n_folds: int,
) -> float:
    """Estimate EVPPI via deterministic interleaved K-fold cross-fitting."""
    n_samples, n_params = param_matrix.shape
    n_features = _polynomial_feature_count(n_params)
    min_train = n_samples - math.ceil(n_samples / n_folds)
    min_required = max(10, 2 * n_features)
    if min_train < min_required:
        raise_input_error(
            f"Insufficient samples ({n_samples}) for {n_params} gate parameter(s) "
            f"({n_features} polynomial features across {n_folds} folds; "
            f"each training fold needs at least {min_required} rows, got {min_train})."
        )

    fold_ids = np.arange(n_samples) % n_folds
    oos_gain = np.empty(n_samples, dtype=np.float64)
    for fold in range(n_folds):
        val_mask = fold_ids == fold
        train_mask = ~val_mask

        x_train = param_matrix[train_mask]
        x_val = param_matrix[val_mask]
        y_train = nb_matrix[train_mask]
        y_val = nb_matrix[val_mask]

        means = np.mean(x_train, axis=0)
        stds = np.std(x_train, axis=0)
        stds = np.where(stds > 1e-18, stds, 1.0)

        d_train = _build_polynomial_design(x_train, means, stds)
        d_val = _build_polynomial_design(x_val, means, stds)

        xtx = d_train.T @ d_train
        reg = np.eye(xtx.shape[0], dtype=np.float64) * ridge
        reg[0, 0] = 0.0
        beta = np.linalg.solve(xtx + reg, d_train.T @ y_train)
        pred_val = d_val @ beta
        if not np.all(np.isfinite(pred_val)):
            raise_input_error(
                "Cross-fitted predictions exceed the finite numerical range."
            )
        chosen = np.argmax(pred_val, axis=1)
        oos_gain[val_mask] = (
            y_val[np.arange(y_val.shape[0]), chosen] - y_val[:, current_optimal_index]
        )

    try:
        raw_evppi = math.fsum(float(value) for value in oos_gain) / n_samples
    except OverflowError:
        raise_input_error("Cross-fitted gains exceed the finite numerical range.")
    return min(evpi_per_decision, max(0.0, raw_evppi))


@dataclass(frozen=True)
class EvidenceGateSpec:
    """Specification for one candidate evidence-collection gate.

    ``expected_evppi_capture_fraction`` is an assumed fraction of EVPPI captured
    by the proposed study (a planning heuristic in ``[0, 1]``, distinct from
    preposterior EVSI and from raw parameter variance reduction).
    """

    gate_id: str
    parameters: tuple[str, ...]
    study_cost: float
    expected_evppi_capture_fraction: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BlockerBountyGateResult:
    """Ranked VOI and heuristic study-value metrics for one evidence gate."""

    bounty_rank: int
    gate_id: str
    parameters: list[str]
    evppi_per_decision: float
    evppi_population: float
    expected_evppi_capture_fraction: float
    heuristic_study_value_population: float
    study_cost: float
    heuristic_enbs: float
    heuristic_benefit_cost_ratio: float | None
    positive_heuristic_enbs: bool
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary summary."""
        return {
            "bounty_rank": self.bounty_rank,
            "gate_id": self.gate_id,
            "parameters": list(self.parameters),
            "evppi_per_decision": self.evppi_per_decision,
            "evppi_population": self.evppi_population,
            "expected_evppi_capture_fraction": self.expected_evppi_capture_fraction,
            "heuristic_study_value_population": self.heuristic_study_value_population,
            "study_cost": self.study_cost,
            "heuristic_enbs": self.heuristic_enbs,
            "heuristic_benefit_cost_ratio": self.heuristic_benefit_cost_ratio,
            "positive_heuristic_enbs": self.positive_heuristic_enbs,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BlockerBountyResult:
    """Ranked Blocker-Bounty VOI output across candidate evidence gates."""

    n_samples: int
    n_folds: int
    value_estimation_method: str
    strategy_names: list[str]
    current_optimal_strategy: str
    expected_net_benefit_by_strategy: dict[str, float]
    population: float
    time_horizon_years: float
    discount_rate: float
    annuity_factor: float
    evpi_per_decision: float
    evpi_population: float
    blocker_bounty_table: list[BlockerBountyGateResult]
    top_blocker_gate_id: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary summary."""
        return {
            "analysis_type": "blocker_bounty_voi",
            "n_samples": self.n_samples,
            "n_folds": self.n_folds,
            "value_estimation_method": self.value_estimation_method,
            "strategy_names": list(self.strategy_names),
            "current_optimal_strategy": self.current_optimal_strategy,
            "expected_net_benefit_by_strategy": dict(
                self.expected_net_benefit_by_strategy
            ),
            "population": self.population,
            "time_horizon_years": self.time_horizon_years,
            "discount_rate": self.discount_rate,
            "annuity_factor": self.annuity_factor,
            "evpi_per_decision": self.evpi_per_decision,
            "evpi_population": self.evpi_population,
            "blocker_bounty_table": [
                row.to_dict() for row in self.blocker_bounty_table
            ],
            "top_blocker_gate_id": self.top_blocker_gate_id,
        }


def _validate_gate_spec(spec: EvidenceGateSpec) -> EvidenceGateSpec:
    gate_id = str(spec.gate_id).strip()
    if not gate_id:
        raise_input_error("Each gate definition requires a non-empty `gate_id`.")
    params = tuple(str(p).strip() for p in spec.parameters)
    if not params or any(not p for p in params):
        raise_input_error(f"Gate {gate_id!r} must specify non-empty parameter names.")
    cost = _finite_float(spec.study_cost, f"gate[{gate_id}].study_cost")
    if cost < 0.0:
        raise_input_error(f"Gate {gate_id!r} study_cost must be non-negative.")
    capture = _finite_float(
        spec.expected_evppi_capture_fraction,
        f"gate[{gate_id}].expected_evppi_capture_fraction",
    )
    if not (0.0 <= capture <= 1.0):
        raise_input_error(
            f"Gate {gate_id!r} expected_evppi_capture_fraction must lie in [0, 1]."
        )
    return EvidenceGateSpec(
        gate_id=gate_id,
        parameters=params,
        study_cost=cost,
        expected_evppi_capture_fraction=capture,
        metadata=dict(spec.metadata),
    )


def _coerce_gate_spec(gate: EvidenceGateSpec | Mapping[str, Any]) -> EvidenceGateSpec:
    if isinstance(gate, EvidenceGateSpec):
        return _validate_gate_spec(gate)
    if not isinstance(gate, Mapping):
        raise_input_error(
            "Each gate definition must be an EvidenceGateSpec or mapping."
        )
    gate_id = str(gate.get("gate_id", "")).strip()
    raw_params = gate.get("parameters")
    if raw_params is None:
        single = gate.get("parameter")
        if single is None:
            raise_input_error(f"Gate {gate_id!r} requires `parameters` or `parameter`.")
        params = (str(single).strip(),)
    else:
        params = tuple(str(p).strip() for p in raw_params)
    cost_key = "study_cost" if "study_cost" in gate else "study_cost_aud"
    cost = _finite_float(gate.get(cost_key, 0.0), f"gate[{gate_id}].study_cost")
    capture = _finite_float(
        gate.get("expected_evppi_capture_fraction", 1.0),
        f"gate[{gate_id}].expected_evppi_capture_fraction",
    )
    reserved = {
        "gate_id",
        "parameter",
        "parameters",
        "study_cost",
        "study_cost_aud",
        "expected_evppi_capture_fraction",
        "metadata",
    }
    meta = (
        dict(gate.get("metadata", {}))
        if isinstance(gate.get("metadata"), Mapping)
        else {}
    )
    for k, v in gate.items():
        if k not in reserved and k not in meta:
            meta[k] = v
    return _validate_gate_spec(
        EvidenceGateSpec(
            gate_id=gate_id,
            parameters=params,
            study_cost=cost,
            expected_evppi_capture_fraction=capture,
            metadata=meta,
        )
    )


def blocker_bounty_evppi(
    *,
    nb_matrix: Sequence[Sequence[float]] | np.ndarray,
    strategy_names: Sequence[str],
    parameter_samples: Mapping[str, Sequence[float]],
    gate_definitions: Sequence[EvidenceGateSpec | Mapping[str, Any]],
    population: float,
    time_horizon_years: float,
    discount_rate: float = 0.05,
    ridge: float = 1e-6,
    n_folds: int = 5,
) -> BlockerBountyResult:
    """Rank evidence-collection gates by cross-fitted EVPPI and heuristic value.

    Heuristic study value is computed as
    ``evppi_population * expected_evppi_capture_fraction``. It is a planning
    prioritisation heuristic rather than a preposterior EVSI estimator.

    EVPI uses the shared Rust expected-regret kernel. Regression responses are
    centered within each state; chosen-versus-current gains are differenced
    before averaging. This preserves the same cross-fitted ridge estimator
    while avoiding cancellation from large action-common offsets. Values are
    represented binary64 inputs, not arbitrary-precision decimal quantities.
    """
    names = list(strategy_names)
    if not names or len(set(names)) != len(names):
        raise_input_error("`strategy_names` must be non-empty and unique.")
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise_input_error("`n_folds` must be an integer >= 2.")

    nb = np.asarray(nb_matrix, dtype=np.float64)
    if nb.ndim != 2 or nb.shape[0] < 8 or nb.shape[1] != len(names):
        raise_input_error(
            "`nb_matrix` must have shape (n_samples >= 8, len(strategy_names))."
        )
    if not np.all(np.isfinite(nb)):
        raise_input_error("`nb_matrix` must contain only finite numbers.")

    n_samples, n_strategies = nb.shape
    params: dict[str, np.ndarray] = {}
    for pname, col in parameter_samples.items():
        arr = np.asarray(col, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != n_samples or not np.all(np.isfinite(arr)):
            raise_input_error(
                f"Parameter {pname!r} must be a finite 1D sequence of length {n_samples}."
            )
        params[str(pname)] = arr

    pop = _finite_float(population, "population")
    if pop <= 0.0:
        raise_input_error("`population` must be positive.")
    horizon = _finite_float(time_horizon_years, "time_horizon_years")
    dr = _finite_float(discount_rate, "discount_rate")
    ridge_val = _finite_float(ridge, "ridge")
    if ridge_val <= 0.0:
        raise_input_error("`ridge` must be positive.")
    annuity = _annuity_factor(horizon, dr)
    scale = pop * annuity

    with np.errstate(over="ignore", invalid="ignore"):
        decision_nb = nb - np.max(nb, axis=1, keepdims=True)
        strategy_means = np.mean(nb, axis=0)
    if not np.all(np.isfinite(decision_nb)) or not np.all(np.isfinite(strategy_means)):
        raise_input_error(
            "Net-benefit decision differences or means exceed the finite numerical range."
        )
    # Each column is nonpositive. Normalizing before summation avoids an
    # overflowing sum or per-observation division that erases subnormal means.
    scales = [
        0.0 if maximum == 0.0 else math.ldexp(1.0, math.frexp(float(maximum))[1] - 1)
        for maximum in np.max(np.abs(decision_nb), axis=0)
    ]
    decision_means = np.array(
        [
            0.0
            if scale == 0.0
            else (
                math.fsum(float(value / scale) for value in decision_nb[:, index])
                / n_samples
            )
            * scale
            for index, scale in enumerate(scales)
        ]
    )
    opt_idx = int(np.argmax(decision_means))
    evpi_per_decision = 0.0 if n_strategies == 1 else _runtime.compute_evpi(nb)
    evpi_population = evpi_per_decision * scale

    if not gate_definitions:
        raise_input_error("`gate_definitions` must be non-empty.")

    seen_ids: set[str] = set()
    rows: list[BlockerBountyGateResult] = []
    for raw_gate in gate_definitions:
        spec = _coerce_gate_spec(raw_gate)
        if spec.gate_id in seen_ids:
            raise_input_error(f"Duplicate gate_id: {spec.gate_id!r}.")
        seen_ids.add(spec.gate_id)
        missing = [p for p in spec.parameters if p not in params]
        if missing:
            raise_input_error(
                f"Gate {spec.gate_id!r} references missing parameters: {missing}."
            )

        if n_strategies == 1:
            evppi_per_decision = 0.0
        else:
            pmat = np.column_stack([params[p] for p in spec.parameters])
            evppi_per_decision = _cross_fitted_evppi_per_decision(
                decision_nb,
                pmat,
                current_optimal_index=opt_idx,
                evpi_per_decision=evpi_per_decision,
                ridge=ridge_val,
                n_folds=n_folds,
            )

        evppi_pop = evppi_per_decision * scale
        heuristic_value_pop = evppi_pop * spec.expected_evppi_capture_fraction
        heuristic_enbs = heuristic_value_pop - spec.study_cost
        heuristic_bcr = (
            None if spec.study_cost == 0.0 else heuristic_value_pop / spec.study_cost
        )
        rows.append(
            BlockerBountyGateResult(
                bounty_rank=0,
                gate_id=spec.gate_id,
                parameters=list(spec.parameters),
                evppi_per_decision=evppi_per_decision,
                evppi_population=evppi_pop,
                expected_evppi_capture_fraction=spec.expected_evppi_capture_fraction,
                heuristic_study_value_population=heuristic_value_pop,
                study_cost=spec.study_cost,
                heuristic_enbs=heuristic_enbs,
                heuristic_benefit_cost_ratio=heuristic_bcr,
                positive_heuristic_enbs=heuristic_enbs > 0.0,
                metadata=dict(spec.metadata),
            )
        )

    rows.sort(key=lambda r: (-r.evppi_population, -r.heuristic_enbs, r.gate_id))
    ranked = [
        BlockerBountyGateResult(
            bounty_rank=idx,
            gate_id=r.gate_id,
            parameters=r.parameters,
            evppi_per_decision=r.evppi_per_decision,
            evppi_population=r.evppi_population,
            expected_evppi_capture_fraction=r.expected_evppi_capture_fraction,
            heuristic_study_value_population=r.heuristic_study_value_population,
            study_cost=r.study_cost,
            heuristic_enbs=r.heuristic_enbs,
            heuristic_benefit_cost_ratio=r.heuristic_benefit_cost_ratio,
            positive_heuristic_enbs=r.positive_heuristic_enbs,
            metadata=r.metadata,
        )
        for idx, r in enumerate(rows, start=1)
    ]

    return BlockerBountyResult(
        n_samples=n_samples,
        n_folds=n_folds,
        value_estimation_method=VALUE_ESTIMATION_METHOD,
        strategy_names=names,
        current_optimal_strategy=names[opt_idx],
        expected_net_benefit_by_strategy={
            names[d]: float(strategy_means[d]) for d in range(n_strategies)
        },
        population=pop,
        time_horizon_years=horizon,
        discount_rate=dr,
        annuity_factor=annuity,
        evpi_per_decision=evpi_per_decision,
        evpi_population=evpi_population,
        blocker_bounty_table=ranked,
        top_blocker_gate_id=ranked[0].gate_id,
    )
