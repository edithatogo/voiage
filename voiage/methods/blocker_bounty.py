"""Evidence-gate Blocker-Bounty EVPPI, EVSI, and ENBS ranking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from voiage.exceptions import raise_input_error

if TYPE_CHECKING:
    from collections.abc import Sequence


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
    return (1.0 - (1.0 + discount_rate) ** (-time_horizon)) / discount_rate


def _fit_conditional_nb_polynomial_ridge(
    nb_matrix: np.ndarray,
    param_matrix: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Estimate E[NB_d | x] using standardized quadratic + interaction ridge."""
    n_samples = nb_matrix.shape[0]
    n_params = param_matrix.shape[1]

    means = np.mean(param_matrix, axis=0)
    stds = np.std(param_matrix, axis=0)
    stds = np.where(stds > 1e-18, stds, 1.0)
    z = (param_matrix - means) / stds

    features = [np.ones((n_samples, 1), dtype=np.float64), z, z**2]
    features.extend(
        (z[:, i] * z[:, j])[:, None]
        for i in range(n_params)
        for j in range(i + 1, n_params)
    )
    design = np.hstack(features)

    xtx = design.T @ design
    reg = np.eye(xtx.shape[0], dtype=np.float64) * ridge
    reg[0, 0] = 0.0
    beta = np.linalg.solve(xtx + reg, design.T @ nb_matrix)
    return design @ beta


@dataclass(frozen=True)
class EvidenceGateSpec:
    """Specification for one candidate evidence-collection gate."""

    gate_id: str
    parameters: tuple[str, ...]
    study_cost: float
    sample_variance_reduction: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BlockerBountyGateResult:
    """Ranked VOI metrics for one evidence gate."""

    bounty_rank: int
    gate_id: str
    parameters: list[str]
    evppi_per_decision: float
    evppi_population: float
    evsi_population: float
    study_cost: float
    enbs: float
    benefit_cost_ratio: float | None
    positive_enbs: bool
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary summary."""
        return {
            "bounty_rank": self.bounty_rank,
            "gate_id": self.gate_id,
            "parameters": list(self.parameters),
            "evppi_per_decision": self.evppi_per_decision,
            "evppi_population": self.evppi_population,
            "evsi_population": self.evsi_population,
            "study_cost": self.study_cost,
            "enbs": self.enbs,
            "benefit_cost_ratio": self.benefit_cost_ratio,
            "positive_enbs": self.positive_enbs,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BlockerBountyResult:
    """Ranked Blocker-Bounty VOI output across candidate evidence gates."""

    n_samples: int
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


def _coerce_gate_spec(gate: EvidenceGateSpec | Mapping[str, Any]) -> EvidenceGateSpec:
    if isinstance(gate, EvidenceGateSpec):
        return gate
    if not isinstance(gate, Mapping):
        raise_input_error(
            "Each gate definition must be an EvidenceGateSpec or mapping."
        )
    gate_id = str(gate.get("gate_id", "")).strip()
    if not gate_id:
        raise_input_error("Each gate definition requires a non-empty `gate_id`.")
    raw_params = gate.get("parameters")
    if raw_params is None:
        single = gate.get("parameter")
        if single is None:
            raise_input_error(f"Gate {gate_id!r} requires `parameters` or `parameter`.")
        params = (str(single).strip(),)
    else:
        params = tuple(str(p).strip() for p in raw_params)
    if not params or any(not p for p in params):
        raise_input_error(f"Gate {gate_id!r} must specify non-empty parameter names.")
    cost_key = "study_cost" if "study_cost" in gate else "study_cost_aud"
    cost = _finite_float(gate.get(cost_key, 0.0), f"gate[{gate_id}].study_cost")
    vr = _finite_float(
        gate.get("sample_variance_reduction", 1.0),
        f"gate[{gate_id}].sample_variance_reduction",
    )
    reserved = {
        "gate_id",
        "parameter",
        "parameters",
        "study_cost",
        "study_cost_aud",
        "sample_variance_reduction",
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
    return EvidenceGateSpec(
        gate_id=gate_id,
        parameters=params,
        study_cost=cost,
        sample_variance_reduction=vr,
        metadata=meta,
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
) -> BlockerBountyResult:
    """Rank evidence-collection gates by EVPPI, EVSI, and ENBS."""
    names = list(strategy_names)
    if not names or len(set(names)) != len(names):
        raise_input_error("`strategy_names` must be non-empty and unique.")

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

    strategy_means = np.mean(nb, axis=0)
    opt_idx = int(np.argmax(strategy_means))
    max_expected = float(strategy_means[opt_idx])
    evpi_per_decision = (
        0.0
        if n_strategies == 1
        else max(0.0, float(np.mean(np.max(nb, axis=1)) - max_expected))
    )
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
        if spec.study_cost < 0.0:
            raise_input_error(f"Gate {spec.gate_id!r} study_cost must be non-negative.")
        if not (0.0 <= spec.sample_variance_reduction <= 1.0):
            raise_input_error(
                f"Gate {spec.gate_id!r} sample_variance_reduction must lie in [0, 1]."
            )
        missing = [p for p in spec.parameters if p not in params]
        if missing:
            raise_input_error(
                f"Gate {spec.gate_id!r} references missing parameters: {missing}."
            )

        if n_strategies == 1:
            evppi_per_decision = 0.0
        else:
            pmat = np.column_stack([params[p] for p in spec.parameters])
            fitted = _fit_conditional_nb_polynomial_ridge(nb, pmat, ridge=ridge_val)
            raw_evppi = float(np.mean(np.max(fitted, axis=1)) - max_expected)
            evppi_per_decision = min(evpi_per_decision, max(0.0, raw_evppi))

        evppi_pop = evppi_per_decision * scale
        evsi_pop = evppi_pop * spec.sample_variance_reduction
        enbs = evsi_pop - spec.study_cost
        bcr = None if spec.study_cost == 0.0 else evsi_pop / spec.study_cost
        rows.append(
            BlockerBountyGateResult(
                bounty_rank=0,
                gate_id=spec.gate_id,
                parameters=list(spec.parameters),
                evppi_per_decision=evppi_per_decision,
                evppi_population=evppi_pop,
                evsi_population=evsi_pop,
                study_cost=spec.study_cost,
                enbs=enbs,
                benefit_cost_ratio=bcr,
                positive_enbs=enbs > 0.0,
                metadata=dict(spec.metadata),
            )
        )

    rows.sort(key=lambda r: (-r.evppi_population, -r.enbs, r.gate_id))
    ranked = [
        BlockerBountyGateResult(
            bounty_rank=idx,
            gate_id=r.gate_id,
            parameters=r.parameters,
            evppi_per_decision=r.evppi_per_decision,
            evppi_population=r.evppi_population,
            evsi_population=r.evsi_population,
            study_cost=r.study_cost,
            enbs=r.enbs,
            benefit_cost_ratio=r.benefit_cost_ratio,
            positive_enbs=r.positive_enbs,
            metadata=r.metadata,
        )
        for idx, r in enumerate(rows, start=1)
    ]

    return BlockerBountyResult(
        n_samples=n_samples,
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
