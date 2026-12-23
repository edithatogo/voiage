"""Atkinson and Kolm equally distributed equivalent health (EDEH) DCEA."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

from voiage.exceptions import raise_input_error

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise_input_error(f"`{name}` must be a finite numeric value.")
    result = float(value)
    if not math.isfinite(result):
        raise_input_error(f"`{name}` must be finite.")
    return result


def _normalize_weights(
    weights: Sequence[float] | None,
    n_groups: int,
) -> list[float]:
    if weights is None:
        return [1.0 / n_groups] * n_groups
    if len(weights) != n_groups:
        raise_input_error("`group_weights` length must match health outcome length.")
    raw = [_finite_float(w, "group_weights") for w in weights]
    if any(w < 0.0 for w in raw):
        raise_input_error("`group_weights` must be non-negative.")
    total = math.fsum(raw)
    if total <= 0.0:
        raise_input_error("`group_weights` must sum to a positive value.")
    return [w / total for w in raw]


def _atkinson_edeh(
    values: Sequence[float],
    weights: Sequence[float],
    epsilon: float,
) -> float:
    if any(v <= 0.0 for v in values):
        raise_input_error("Atkinson EDEH requires strictly positive health outcomes.")
    active = [(w, v) for w, v in zip(weights, values, strict=True) if w > 0.0]
    if epsilon == 0.0:
        return math.fsum(w * v for w, v in active)

    log_values = [math.log(v) for _, v in active]
    u_bar = math.fsum(w * lv for (w, _), lv in zip(active, log_values, strict=True))
    devs = [lv - u_bar for lv in log_values]
    s = 1.0 - epsilon
    max_abs_d = max(abs(d) for d in devs)
    if s == 0.0 or max_abs_d == 0.0:
        return math.exp(u_bar)

    # Cumulant expansion around u_bar avoids catastrophic cancellation near epsilon = 1.
    if abs(s) * max_abs_d < 1e-4:
        m2 = math.fsum(w * (d**2) for (w, _), d in zip(active, devs, strict=True))
        m3 = math.fsum(w * (d**3) for (w, _), d in zip(active, devs, strict=True))
        m4 = math.fsum(w * (d**4) for (w, _), d in zip(active, devs, strict=True))
        log_edeh = (
            u_bar
            + 0.5 * s * m2
            + (s**2 / 6.0) * m3
            + (s**3 / 24.0) * (m4 - 3.0 * m2 * m2)
        )
        return math.exp(log_edeh)

    m = max(s * d for d in devs)
    shifted = math.fsum(
        w * math.exp(s * d - m) for (w, _), d in zip(active, devs, strict=True)
    )
    if shifted <= 0.0 or not math.isfinite(shifted):
        raise_input_error("Atkinson EDEH computation underflowed or became non-finite.")
    return math.exp(u_bar + (m + math.log(shifted)) / s)


def _kolm_edeh(
    values: Sequence[float],
    weights: Sequence[float],
    alpha: float,
) -> float:
    active = [(w, v) for w, v in zip(weights, values, strict=True) if w > 0.0]
    mean_v = math.fsum(w * v for w, v in active)
    if alpha == 0.0:
        return mean_v
    devs = [v - mean_v for _, v in active]
    max_abs_d = max(abs(d) for d in devs)
    if max_abs_d == 0.0:
        return mean_v
    # Cumulant expansion around mean_v avoids catastrophic cancellation near alpha = 0.
    if alpha * max_abs_d < 1e-4:
        m2 = math.fsum(w * (d**2) for (w, _), d in zip(active, devs, strict=True))
        m3 = math.fsum(w * (d**3) for (w, _), d in zip(active, devs, strict=True))
        m4 = math.fsum(w * (d**4) for (w, _), d in zip(active, devs, strict=True))
        return (
            mean_v
            - 0.5 * alpha * m2
            + (alpha**2 / 6.0) * m3
            - (alpha**3 / 24.0) * (m4 - 3.0 * m2 * m2)
        )
    # Shift by minimum value among positive-weight groups so exp(-alpha * (v - v_min)) stays in (0, 1].
    v_min = min(v for _, v in active)
    shifted = math.fsum(w * math.exp(-alpha * (v - v_min)) for w, v in active)
    if shifted <= 0.0 or not math.isfinite(shifted):
        raise_input_error("Kolm EDEH computation underflowed or became non-finite.")
    return v_min - math.log(shifted) / alpha


def _equity_efficiency_quadrant(
    delta_mean_health: float,
    delta_equity_metric: float,
    *,
    tol: float = 1e-12,
) -> str:
    eff_pos = delta_mean_health > tol
    eff_neg = delta_mean_health < -tol
    eq_pos = delta_equity_metric > tol
    eq_neg = delta_equity_metric < -tol
    if eff_pos and eq_pos:
        return "win_win"
    if eff_neg and eq_pos:
        return "equity_tradeoff"
    if eff_pos and eq_neg:
        return "efficiency_tradeoff"
    if eff_neg and eq_neg:
        return "lose_lose"
    return "neutral"


@dataclass(frozen=True)
class AtkinsonKolmStrategyMetrics:
    """Equity-adjusted health metrics for one strategy distribution."""

    mean_health: float
    atkinson_edeh: float
    kolm_edeh: float
    atkinson_inequality_index: float
    kolm_inequality_index: float

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable representation."""
        return {
            "mean_health": self.mean_health,
            "atkinson_edeh": self.atkinson_edeh,
            "kolm_edeh": self.kolm_edeh,
            "atkinson_inequality_index": self.atkinson_inequality_index,
            "kolm_inequality_index": self.kolm_inequality_index,
        }


@dataclass(frozen=True)
class AtkinsonKolmDCEAResult:
    """Result of comparing baseline and intervention health distributions."""

    group_labels: list[str]
    group_weights: list[float]
    atkinson_epsilon: float
    kolm_alpha: float
    baseline: AtkinsonKolmStrategyMetrics
    intervention: AtkinsonKolmStrategyMetrics
    delta_mean_health: float
    delta_atkinson_edeh: float
    delta_kolm_edeh: float
    delta_atkinson_equity: float
    delta_kolm_equity: float
    equity_efficiency_quadrant_atkinson: str
    equity_efficiency_quadrant_kolm: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary summary."""
        return {
            "analysis_type": "dcea_atkinson_kolm",
            "group_labels": list(self.group_labels),
            "group_weights": list(self.group_weights),
            "atkinson_epsilon": self.atkinson_epsilon,
            "kolm_alpha": self.kolm_alpha,
            "baseline": self.baseline.to_dict(),
            "intervention": self.intervention.to_dict(),
            "delta_mean_health": self.delta_mean_health,
            "delta_atkinson_edeh": self.delta_atkinson_edeh,
            "delta_kolm_edeh": self.delta_kolm_edeh,
            "delta_atkinson_equity": self.delta_atkinson_equity,
            "delta_kolm_equity": self.delta_kolm_equity,
            "equity_efficiency_quadrant_atkinson": (
                self.equity_efficiency_quadrant_atkinson
            ),
            "equity_efficiency_quadrant_kolm": self.equity_efficiency_quadrant_kolm,
        }


def _strategy_metrics(
    values: Sequence[float],
    weights: Sequence[float],
    epsilon: float,
    alpha: float,
) -> AtkinsonKolmStrategyMetrics:
    mean_h = math.fsum(w * v for w, v in zip(weights, values, strict=True))
    atk_edeh = _atkinson_edeh(values, weights, epsilon)
    kolm_edeh = _kolm_edeh(values, weights, alpha)
    atk_idx = 0.0 if mean_h == 0.0 else 1.0 - atk_edeh / mean_h
    kolm_idx = mean_h - kolm_edeh
    return AtkinsonKolmStrategyMetrics(
        mean_health=mean_h,
        atkinson_edeh=atk_edeh,
        kolm_edeh=kolm_edeh,
        atkinson_inequality_index=atk_idx,
        kolm_inequality_index=kolm_idx,
    )


def dcea_atkinson_kolm(
    baseline_health: Sequence[float],
    intervention_health: Sequence[float],
    *,
    group_weights: Sequence[float] | None = None,
    group_labels: Sequence[str] | None = None,
    atkinson_epsilon: float = 1.0,
    kolm_alpha: float = 0.1,
    quadrant_tolerance: float = 1e-12,
    metadata: Mapping[str, Any] | None = None,
) -> AtkinsonKolmDCEAResult:
    """Compute Atkinson and Kolm EDEH distributional cost-effectiveness metrics.

    Parameters
    ----------
    baseline_health : Sequence[float]
        Strictly positive baseline health outcomes per equity group.
    intervention_health : Sequence[float]
        Strictly positive intervention health outcomes per equity group.
    group_weights : Sequence[float], optional
        Non-negative population shares per group (normalized internally).
    group_labels : Sequence[str], optional
        Optional display labels for each group.
    atkinson_epsilon : float, default 1.0
        Atkinson inequality aversion parameter (``>= 0``).
    kolm_alpha : float, default 0.1
        Kolm absolute inequality aversion parameter (``>= 0``).
    quadrant_tolerance : float, default 1e-12
        Numerical tolerance used for equity-efficiency quadrant classification.
    metadata : Mapping[str, Any], optional
        Unused placeholder for caller metadata compatibility.
    """
    del metadata
    n_groups = len(baseline_health)
    if n_groups == 0:
        raise_input_error("Health outcome sequences must be non-empty.")
    if len(intervention_health) != n_groups:
        raise_input_error(
            "`baseline_health` and `intervention_health` must have equal length."
        )
    if group_labels is None:
        labels = [f"group_{i}" for i in range(n_groups)]
    else:
        if len(group_labels) != n_groups:
            raise_input_error("`group_labels` length must match health outcomes.")
        labels = [str(lbl) for lbl in group_labels]

    base = [_finite_float(v, "baseline_health") for v in baseline_health]
    interv = [_finite_float(v, "intervention_health") for v in intervention_health]
    epsilon = _finite_float(atkinson_epsilon, "atkinson_epsilon")
    alpha = _finite_float(kolm_alpha, "kolm_alpha")
    tol = _finite_float(quadrant_tolerance, "quadrant_tolerance")
    if epsilon < 0.0:
        raise_input_error("`atkinson_epsilon` must be non-negative.")
    if alpha < 0.0:
        raise_input_error("`kolm_alpha` must be non-negative.")
    if tol < 0.0:
        raise_input_error("`quadrant_tolerance` must be non-negative.")

    weights = _normalize_weights(group_weights, n_groups)
    base_m = _strategy_metrics(base, weights, epsilon, alpha)
    int_m = _strategy_metrics(interv, weights, epsilon, alpha)

    delta_mean = int_m.mean_health - base_m.mean_health
    delta_atk_edeh = int_m.atkinson_edeh - base_m.atkinson_edeh
    delta_kolm_edeh = int_m.kolm_edeh - base_m.kolm_edeh
    delta_atk_eq = delta_atk_edeh - delta_mean
    delta_kolm_eq = delta_kolm_edeh - delta_mean

    return AtkinsonKolmDCEAResult(
        group_labels=labels,
        group_weights=weights,
        atkinson_epsilon=epsilon,
        kolm_alpha=alpha,
        baseline=base_m,
        intervention=int_m,
        delta_mean_health=delta_mean,
        delta_atkinson_edeh=delta_atk_edeh,
        delta_kolm_edeh=delta_kolm_edeh,
        delta_atkinson_equity=delta_atk_eq,
        delta_kolm_equity=delta_kolm_eq,
        equity_efficiency_quadrant_atkinson=_equity_efficiency_quadrant(
            delta_mean, delta_atk_eq, tol=tol
        ),
        equity_efficiency_quadrant_kolm=_equity_efficiency_quadrant(
            delta_mean, delta_kolm_eq, tol=tol
        ),
    )
