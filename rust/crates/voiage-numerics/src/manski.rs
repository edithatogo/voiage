//! Exact bounded-outcome partial identification from four conditional means.

use voiage_domain::BigRational;

use crate::NumericalInputError;

/// Direction of a monotone treatment response assumption.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MonotoneTreatmentResponse {
    /// Treatment never lowers an individual's outcome.
    Nonnegative,
    /// Treatment never raises an individual's outcome.
    Nonpositive,
}

/// Exact rational inputs for a binary-treatment, bounded-outcome problem.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManskiInput {
    /// Observed outcome mean in the treated group, excluding missing outcomes.
    pub y_treated_obs: BigRational,
    /// Observed outcome mean in the control group, excluding missing outcomes.
    pub y_control_obs: BigRational,
    /// Population share assigned treatment, strictly between zero and one.
    pub treated_share: BigRational,
    /// Lower support endpoint, in the outcome's units.
    pub y_min: BigRational,
    /// Upper support endpoint, strictly greater than the lower endpoint.
    pub y_max: BigRational,
    /// Fraction of treated outcomes missing, in the half-open interval [0, 1).
    pub p_missing_treated: BigRational,
    /// Fraction of control outcomes missing, in the half-open interval [0, 1).
    pub p_missing_control: BigRational,
    /// Optional individual monotone treatment response assumption.
    pub assume_mtr: Option<MonotoneTreatmentResponse>,
    /// Whether both potential-outcome means are higher among the treated.
    pub assume_mts: bool,
}

/// Sharp average treatment effect bounds under the declared assumptions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManskiBounds {
    /// Bounds using only the observed means, missingness and outcome support.
    pub worst_case_bounds: [BigRational; 2],
    /// Bounds after assumptions, or `None` for an incompatible assumption set.
    pub tightened_bounds: Option<[BigRational; 2]>,
}

fn canonical(value: &BigRational) -> Result<BigRational, NumericalInputError> {
    if value.denom() == &0.into() {
        return Err(NumericalInputError::invalid(
            "rational",
            "Rational inputs must have nonzero denominators",
        ));
    }
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

/// Calculate exact bounded-outcome ATE intervals without a floating tolerance.
///
/// Let `a = E[Y(1)|D=1]`, `b = E[Y(0)|D=0]`, `c = E[Y(1)|D=0]` and
/// `d = E[Y(0)|D=1]`. Missingness widens `a` and `b` within the declared support.
/// MTS means `a >= c` and `d >= b`; nonnegative MTR means `a >= d` and `c >= b`.
/// Nonpositive MTR reverses the latter inequalities. No exchangeability,
/// exclusion, empirical acceptance or publication permission is inferred.
///
/// # Errors
///
/// Rejects invalid rational values, support, observed means, treatment share
/// or missingness shares. An otherwise valid but incompatible assumption set
/// is represented explicitly by `tightened_bounds = None`.
pub fn manski_bounds(input: &ManskiInput) -> Result<ManskiBounds, NumericalInputError> {
    let treated = canonical(&input.y_treated_obs)?;
    let control = canonical(&input.y_control_obs)?;
    let share = canonical(&input.treated_share)?;
    let lo = canonical(&input.y_min)?;
    let hi = canonical(&input.y_max)?;
    let missing_treated = canonical(&input.p_missing_treated)?;
    let missing_control = canonical(&input.p_missing_control)?;
    let zero = BigRational::from_integer(0.into());
    let one = BigRational::from_integer(1.into());
    if lo >= hi || treated < lo || treated > hi || control < lo || control > hi {
        return Err(NumericalInputError::invalid(
            "outcome_support",
            "Ordered outcome support must contain both observed means",
        ));
    }
    if share <= zero || share >= one {
        return Err(NumericalInputError::invalid(
            "treated_share",
            "Treated share must be strictly between zero and one",
        ));
    }
    if missing_treated < zero
        || missing_treated >= one
        || missing_control < zero
        || missing_control >= one
    {
        return Err(NumericalInputError::invalid(
            "missingness",
            "Missing outcome fractions must lie in [0, 1)",
        ));
    }
    let a_lo = (&one - &missing_treated) * &treated + &missing_treated * &lo;
    let a_hi = (&one - &missing_treated) * &treated + &missing_treated * &hi;
    let b_lo = (&one - &missing_control) * &control + &missing_control * &lo;
    let b_hi = (&one - &missing_control) * &control + &missing_control * &hi;
    let worst_lo = &share * (&a_lo - &hi) + (&one - &share) * (&lo - &b_hi);
    let worst_hi = &share * (&a_hi - &lo) + (&one - &share) * (&hi - &b_lo);
    let mut tightened_lo = worst_lo.clone();
    let mut tightened_hi = worst_hi.clone();
    if input.assume_mts {
        tightened_hi = tightened_hi.min(a_hi - b_lo);
    }
    match input.assume_mtr {
        Some(MonotoneTreatmentResponse::Nonnegative) => {
            tightened_lo = tightened_lo.max(zero);
        }
        Some(MonotoneTreatmentResponse::Nonpositive) => {
            tightened_hi = tightened_hi.min(zero);
        }
        None => {}
    }
    let compatible = tightened_lo <= tightened_hi;
    Ok(ManskiBounds {
        worst_case_bounds: [worst_lo, worst_hi],
        tightened_bounds: compatible.then_some([tightened_lo, tightened_hi]),
    })
}
