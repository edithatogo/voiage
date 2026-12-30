"""Private lazy-loading adapter for the native Rust extension."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, NoReturn

from voiage.exceptions import (
    DimensionMismatchError,
    InputError,
    SerializationError,
    raise_backend_not_available_error,
)

if TYPE_CHECKING:
    import numpy as np

_NATIVE_MODULE = "voiage._core"


def _native() -> Any:
    """Load the private extension only when a Rust-owned operation is used."""
    return import_module(_NATIVE_MODULE)


def _raise_native_error(error: Exception) -> NoReturn:
    """Translate a stable native category without hiding unexpected failures."""
    category = getattr(error, "category", None)
    diagnostic_code = getattr(error, "diagnostic_code", None)
    message = str(error)
    native = _native()
    native_categories = (
        (getattr(native, "InputError", ()), "input"),
        (getattr(native, "DimensionMismatchError", ()), "dimension_mismatch"),
        (getattr(native, "SerializationError", ()), "serialization"),
    )
    for native_error, native_category in native_categories:
        if native_error and isinstance(error, native_error):
            category = native_category
            if len(error.args) == 2:
                diagnostic_code, message = error.args
            break
    if category == "input":
        raise InputError(message, diagnostic_code=diagnostic_code) from error
    if category == "dimension_mismatch":
        raise DimensionMismatchError(
            message,
            diagnostic_code=diagnostic_code,
        ) from error
    if category == "serialization":
        translated = SerializationError(message)
        vars(translated)["diagnostic_code"] = diagnostic_code
        raise translated from error
    raise error


def serialize_ceaf_result(**payload: object) -> dict[str, object]:
    """Return the Rust-owned canonical CEAF result payload."""
    try:
        result = _native().serialize_ceaf_result(**payload)
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def serialize_dominance_result(**payload: object) -> dict[str, object]:
    """Return the Rust-owned canonical dominance result payload."""
    try:
        result = _native().serialize_dominance_result(**payload)
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evpi(net_benefit: np.ndarray | list[list[float]]) -> float:
    """Compute the stable EVPI kernel in Rust."""
    try:
        result = _native().compute_evpi(net_benefit)
    except Exception as error:
        _raise_native_error(error)
    return float(result)


def compute_enbs(evsi_result: float, research_cost: float) -> float:
    """Compute the stable ENBS kernel in Rust."""
    try:
        result = _native().compute_enbs(evsi_result, research_cost)
    except Exception as error:
        _raise_native_error(error)
    return float(result)


def compute_coss(
    *,
    sample_sizes: list[int],
    evsi_values: list[float],
    research_costs: list[float],
    feasible: list[bool],
    tie_policy: str,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict[str, object]:
    """Compute the experimental enumerated COSS kernel in Rust."""
    try:
        result = _native().compute_coss(
            sample_sizes,
            evsi_values,
            research_costs,
            feasible,
            tie_policy,
            absolute_tolerance,
            relative_tolerance,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_coss_selection_uncertainty(
    *,
    sample_sizes: list[int],
    feasible: list[bool],
    joint_enbs_replicates: tuple[tuple[float, ...], ...],
    point_optimal_index: int,
    point_maximum_enbs: float,
    tie_policy: str,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict[str, object]:
    """Summarize dependence-preserving COSS selection uncertainty in Rust."""
    try:
        result = _native().compute_coss_selection_uncertainty(
            sample_sizes,
            feasible,
            joint_enbs_replicates,
            point_optimal_index,
            point_maximum_enbs,
            tie_policy,
            absolute_tolerance,
            relative_tolerance,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evsi_evpi_efficiency(
    evsi: float,
    evpi: float,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict[str, object]:
    """Compute the experimental unclamped EVSI/EVPI ratio in Rust."""
    try:
        result = _native().compute_evsi_evpi_efficiency(
            evsi,
            evpi,
            absolute_tolerance,
            relative_tolerance,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_information_efficiency_uncertainty(
    evsi_replicates: list[float],
    evpi_replicates: list[float],
    point_ratio: float,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict[str, object]:
    """Summarize paired EVSI/EVPI efficiency replicates in Rust."""
    try:
        result = _native().compute_information_efficiency_uncertainty(
            evsi_replicates,
            evpi_replicates,
            point_ratio,
            absolute_tolerance,
            relative_tolerance,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_expected_utility_information(request_json: str) -> dict[str, object]:
    """Compute the canonical expected-utility information result in Rust."""
    try:
        result = _native().compute_expected_utility_information(request_json)
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_heterogeneity(
    net_benefit: list[list[float]], subgroups: list[str]
) -> dict[str, object]:
    """Compute the stable value-of-heterogeneity kernel in Rust."""
    try:
        result = _native().compute_heterogeneity(net_benefit, subgroups)
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_structural_evpi(
    net_benefit_by_structure: list[list[list[float]]],
    structure_probabilities: list[float],
) -> float:
    """Aggregate structural EVPI in the Rust core."""
    try:
        result = _native().compute_structural_evpi(
            net_benefit_by_structure,
            structure_probabilities,
        )
    except Exception as error:
        _raise_native_error(error)
    return float(result)


def compute_structural_evppi(
    net_benefit_by_structure: list[list[list[float]]],
    structure_probabilities: list[float],
    structures_of_interest: list[int],
) -> float:
    """Aggregate structural EVPPI in the Rust core."""
    try:
        result = _native().compute_structural_evppi(
            net_benefit_by_structure,
            structure_probabilities,
            structures_of_interest,
        )
    except Exception as error:
        _raise_native_error(error)
    return float(result)


def compute_dominance(costs: list[float], effects: list[float]) -> dict[str, object]:
    """Compute the stable dominance kernel in Rust."""
    try:
        result = _native().compute_dominance(costs, effects)
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_ceaf(
    net_benefit: list[list[list[float]]],
    wtp_thresholds: list[float],
    confidence_level: float,
) -> dict[str, object]:
    """Compute the stable CEAF kernel in Rust."""
    try:
        result = _native().compute_ceaf(
            net_benefit,
            wtp_thresholds,
            confidence_level,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evppi(
    net_benefit: list[list[float]], parameter_samples: list[list[float]]
) -> float:
    """Compute the stable full-sample linear EVPPI kernel in Rust."""
    try:
        result = _native().compute_evppi(net_benefit, parameter_samples)
    except Exception as error:
        _raise_native_error(error)
    return float(result)


def compute_evppi_variance(
    target_samples: list[float],
    conditioning_groups: list[str],
    bootstrap_replicates: int,
    seed: int,
    convergence_threshold: float,
) -> dict[str, object]:
    """Compute scalar estimation-focused EVPPI variance reduction in Rust."""
    try:
        result = _native().compute_evppi_variance(
            target_samples,
            conditioning_groups,
            bootstrap_replicates,
            seed,
            convergence_threshold,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evsi(
    net_benefit: list[list[float]],
    trial_sample_size: int,
    resample_count: int,
    seed: int,
) -> dict[str, object]:
    """Compute the explicit seeded-bootstrap EVSI kernel in Rust."""
    try:
        result = _native().compute_evsi(
            net_benefit,
            trial_sample_size,
            resample_count,
            seed,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_censored_sequential_evsi(
    experiment_json: str, *, max_branches: int
) -> dict[str, object]:
    """Evaluate the declared censored acquisition schedule in Rust."""
    try:
        result = _native().compute_censored_sequential_evsi(
            experiment_json, max_branches
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_signed_social_information(
    request: dict[str, object],
) -> list[dict[str, object]]:
    """Evaluate admitted finite policy values and ledgers in Rust."""
    try:
        compute = _native().compute_signed_social_information
    except ModuleNotFoundError, AttributeError:
        raise_backend_not_available_error(
            "Signed social information requires the installed Rust extension; "
            "reinstall a supported platform wheel or build the native module."
        )
    try:
        evaluations = compute(request)
    except Exception as error:
        _raise_native_error(error)
    return [dict(value) for value in evaluations]


def compute_credal_decisions(problem_json: str, *, max_bases: int) -> dict[str, object]:
    """Evaluate native affine decisions and retain exact witness fractions."""
    try:
        result = _native().compute_credal_decisions(problem_json, max_bases)
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_manski_bounds(request_json: str) -> dict[str, object]:
    """Calculate bounded-outcome intervals and preserve exact fractions."""
    try:
        result = _native().compute_manski_bounds(request_json)
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evsi_variance(
    prior_target_samples: list[float],
    posterior_variances: list[float],
    predictive_probabilities: list[float],
    probability_tolerance: float,
    bootstrap_replicates: int,
    seed: int,
    convergence_threshold: float,
) -> dict[str, object]:
    """Aggregate scalar estimation-focused EVSI variance reduction in Rust."""
    try:
        result = _native().compute_evsi_variance(
            prior_target_samples,
            posterior_variances,
            predictive_probabilities,
            probability_tolerance,
            bootstrap_replicates,
            seed,
            convergence_threshold,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_estimation_truth_assurance(
    replicate_estimates: list[float],
    true_reduction: float,
    interval_lower: list[float],
    interval_upper: list[float],
    confidence_level: float,
    convergence_threshold: float,
) -> dict[str, object]:
    """Summarize truth-known outer-replicate assurance in Rust."""
    try:
        result = _native().compute_estimation_truth_assurance(
            replicate_estimates,
            true_reduction,
            interval_lower,
            interval_upper,
            confidence_level,
            convergence_threshold,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_normal_normal_two_arm_evsi(
    prior_mean: float,
    prior_standard_deviation: float,
    outcome_standard_deviation: float,
    total_sample_size: int,
    net_benefit_slope: float,
    net_benefit_intercept: float,
) -> float:
    """Compute EVSI for a declared equal-allocation normal study in Rust."""
    try:
        result = _native().compute_normal_normal_two_arm_evsi(
            prior_mean,
            prior_standard_deviation,
            outcome_standard_deviation,
            total_sample_size,
            net_benefit_slope,
            net_benefit_intercept,
        )
    except Exception as error:
        _raise_native_error(error)
    return float(result)


def compute_evsi_efficient_linear(
    net_benefit: list[list[float]],
    parameter_samples: list[list[float]],
    trial_sample_size: int,
) -> dict[str, object]:
    """Compute the explicit deterministic efficient-linear EVSI kernel."""
    try:
        result = _native().compute_evsi_efficient_linear(
            net_benefit,
            parameter_samples,
            trial_sample_size,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evsi_moment_based(
    net_benefit: list[list[float]],
    parameter_samples: list[list[float]],
    trial_sample_size: int,
) -> dict[str, object]:
    """Compute the explicit deterministic moment-based EVSI kernel."""
    try:
        result = _native().compute_evsi_moment_based(
            net_benefit,
            parameter_samples,
            trial_sample_size,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evsi_regression(
    targets: list[list[float]],
    parameter_samples: list[list[float]],
    prediction_samples: list[list[float]],
) -> dict[str, object]:
    """Compute the deterministic Rust regression aggregation kernel."""
    try:
        result = _native().compute_evsi_regression(
            targets,
            parameter_samples,
            prediction_samples,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evppi_nonlinear(
    net_benefit: list[list[float]],
    parameter_samples: list[list[float]],
    *,
    basis: str = "quadratic_interaction",
    knots_per_parameter: int = 5,
    fold_count: int = 5,
    ridge_lambda: float = 1e-6,
) -> dict[str, object]:
    """Compute cross-fitted nonlinear EVPPI and diagnostic summaries in Rust."""
    try:
        result = _native().compute_evppi_nonlinear(
            net_benefit,
            parameter_samples,
            basis,
            knots_per_parameter,
            fold_count,
            ridge_lambda,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evppi_mars_artifact(
    net_benefit: list[list[float]],
    parameter_samples: list[list[float]],
    artifact_json: str,
) -> dict[str, object]:
    """Replay a producer-owned MARS fitted artifact to evaluate EVPPI in Rust."""
    try:
        result = _native().compute_evppi_mars_artifact(
            net_benefit,
            parameter_samples,
            artifact_json,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_evsi_importance_sampling(
    net_benefit: list[list[float]],
    log_weights: list[list[float]],
    *,
    min_ess_threshold: float = 10.0,
    max_khat_threshold: float = 0.7,
) -> dict[str, object]:
    """Compute importance-sampling EVSI with fail-closed ESS and Pareto-k gates."""
    try:
        result = _native().compute_evsi_importance_sampling(
            net_benefit,
            log_weights,
            min_ess_threshold,
            max_khat_threshold,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_beta_binomial_two_arm_evsi(
    alpha_0: float,
    beta_0: float,
    alpha_1: float,
    beta_1: float,
    per_arm_sample_size: int,
    net_benefit_slope: float,
    net_benefit_intercept: float,
) -> float:
    """Compute exact two-arm Beta-Binomial EVSI."""
    try:
        return float(
            _native().compute_beta_binomial_two_arm_evsi(
                alpha_0,
                beta_0,
                alpha_1,
                beta_1,
                per_arm_sample_size,
                net_benefit_slope,
                net_benefit_intercept,
            )
        )
    except Exception as error:
        _raise_native_error(error)
        raise


def compute_gamma_poisson_evsi(
    prior_shape: float,
    prior_rate: float,
    exposure_per_unit: float,
    total_sample_size: int,
    net_benefit_slope: float,
    net_benefit_intercept: float,
) -> float:
    """Compute tail-certified Gamma-Poisson EVSI."""
    try:
        return float(
            _native().compute_gamma_poisson_evsi(
                prior_shape,
                prior_rate,
                exposure_per_unit,
                total_sample_size,
                net_benefit_slope,
                net_benefit_intercept,
            )
        )
    except Exception as error:
        _raise_native_error(error)
        raise


def compute_exponential_time_to_event_evsi(
    prior_shape: float,
    prior_rate: float,
    expected_events: float,
    net_benefit_slope: float,
    net_benefit_intercept: float,
) -> float:
    """Compute deterministic quadrature time-to-event EVSI."""
    try:
        return float(
            _native().compute_exponential_time_to_event_evsi(
                prior_shape,
                prior_rate,
                expected_events,
                net_benefit_slope,
                net_benefit_intercept,
            )
        )
    except Exception as error:
        _raise_native_error(error)
        raise


def compute_evsi_qmc_normal_normal(
    prior_mean: float,
    prior_standard_deviation: float,
    outcome_standard_deviation: float,
    total_sample_size: int,
    net_benefit_slope: float,
    net_benefit_intercept: float,
    num_points: int,
) -> dict[str, object]:
    """Compute deterministic Halton QMC Normal-Normal EVSI."""
    try:
        result = _native().compute_evsi_qmc_normal_normal(
            prior_mean,
            prior_standard_deviation,
            outcome_standard_deviation,
            total_sample_size,
            net_benefit_slope,
            net_benefit_intercept,
            num_points,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_discounted_population_enbs(
    per_patient_evsi: float,
    research_cost: float,
    *,
    discount_rate: float,
    recruitment_delay_years: float,
    time_horizon_years: float,
    incident_population_per_year: float,
) -> float:
    """Compute discounted population ENBS with recruitment delay and time horizon."""
    try:
        return float(
            _native().compute_discounted_population_enbs(
                per_patient_evsi,
                research_cost,
                discount_rate,
                recruitment_delay_years,
                time_horizon_years,
                incident_population_per_year,
            )
        )
    except Exception as error:
        _raise_native_error(error)
        raise


def compute_enumerate_study_portfolio(
    study_ids: list[str],
    costs: list[float],
    standalone_evsis: list[float],
    parameter_groups: list[str],
    interactions: list[tuple[int, int, float]],
    budget: float,
    *,
    require_explicit_overlap_guard: bool = True,
) -> dict[str, object]:
    """Enumerate small research portfolio with overlap/dependence guards."""
    try:
        result = _native().compute_enumerate_study_portfolio(
            study_ids,
            costs,
            standalone_evsis,
            parameter_groups,
            interactions,
            budget,
            require_explicit_overlap_guard,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)


def compute_equity_weighted_study_enbs(
    subgroup_evsi: list[float],
    equity_weights: list[float],
    research_cost: float,
) -> float:
    """Compute equity-weighted study ENBS across subgroups."""
    try:
        return float(
            _native().compute_equity_weighted_study_enbs(
                subgroup_evsi,
                equity_weights,
                research_cost,
            )
        )
    except Exception as error:
        _raise_native_error(error)
        raise


def compute_sequential_adaptive_stopping_regret(
    stage_evsi_remaining: list[float],
    stage_cumulative_costs: list[float],
) -> dict[str, object]:
    """Evaluate sequential adaptive stopping stage and immediate-stop regret."""
    try:
        result = _native().compute_sequential_adaptive_stopping_regret(
            stage_evsi_remaining,
            stage_cumulative_costs,
        )
    except Exception as error:
        _raise_native_error(error)
    return dict(result)
