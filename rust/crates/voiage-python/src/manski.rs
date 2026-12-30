use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::Deserialize;
use serde_json::json;
use voiage_domain::BigRational;
use voiage_numerics::{manski_bounds, ManskiInput, MonotoneTreatmentResponse};

use super::{canonical_id, fraction, invalid, kernel_error, result_to_dict, sha256_hex};

const PARAMETER_IDS: [&str; 7] = [
    "y_treated_obs",
    "y_control_obs",
    "treated_share",
    "y_min",
    "y_max",
    "p_missing_treated",
    "p_missing_control",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema_version: u32,
    outcome_unit: String,
    protected: bool,
    public_promotion_hold: bool,
    parameters: [Parameter; 7],
    assume_mtr: Option<String>,
    assume_mts: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameter {
    parameter_id: String,
    numerator: String,
    denominator: String,
}

fn unsigned_integer(text: &str) -> bool {
    text == "0"
        || (text.starts_with(|value: char| value.is_ascii_digit() && value != '0')
            && text.bytes().all(|value| value.is_ascii_digit()))
}

fn exact(parameter: &Parameter, expected: &str) -> PyResult<BigRational> {
    let magnitude = parameter
        .numerator
        .strip_prefix('-')
        .unwrap_or(&parameter.numerator);
    if parameter.parameter_id != expected
        || parameter.numerator.len() > 1024
        || parameter.denominator.len() > 1024
        || !unsigned_integer(magnitude)
        || parameter.numerator == "-0"
        || !unsigned_integer(&parameter.denominator)
        || parameter.denominator == "0"
    {
        return Err(invalid(
            "Manski parameters require ordered IDs and canonical integer strings",
        ));
    }
    let value = format!("{}/{}", parameter.numerator, parameter.denominator)
        .parse::<BigRational>()
        .map_err(invalid)?;
    if fraction(&value) != [parameter.numerator.clone(), parameter.denominator.clone()] {
        return Err(invalid(
            "Manski fractions must be reduced with a positive denominator",
        ));
    }
    Ok(value)
}

impl Request {
    fn input(&self) -> PyResult<ManskiInput> {
        if self.schema_version != 1 {
            return Err(invalid("Unsupported Manski request schema version"));
        }
        if self.protected {
            return Err(invalid(
                "Protected inputs cannot enter this public experimental boundary",
            ));
        }
        if canonical_id(&self.outcome_unit)?.is_empty() {
            return Err(invalid("A nonempty outcome unit is required"));
        }
        let assume_mtr = match self.assume_mtr.as_deref() {
            None => None,
            Some("nonnegative") => Some(MonotoneTreatmentResponse::Nonnegative),
            Some("nonpositive") => Some(MonotoneTreatmentResponse::Nonpositive),
            Some(_) => return Err(invalid("Unsupported monotone treatment response direction")),
        };
        Ok(ManskiInput {
            y_treated_obs: exact(&self.parameters[0], PARAMETER_IDS[0])?,
            y_control_obs: exact(&self.parameters[1], PARAMETER_IDS[1])?,
            treated_share: exact(&self.parameters[2], PARAMETER_IDS[2])?,
            y_min: exact(&self.parameters[3], PARAMETER_IDS[3])?,
            y_max: exact(&self.parameters[4], PARAMETER_IDS[4])?,
            p_missing_treated: exact(&self.parameters[5], PARAMETER_IDS[5])?,
            p_missing_control: exact(&self.parameters[6], PARAMETER_IDS[6])?,
            assume_mtr,
            assume_mts: self.assume_mts,
        })
    }
}

/// Calculate exact bounds and retain the caller's publication hold.
#[pyfunction]
pub(super) fn compute_manski_bounds<'py>(
    py: Python<'py>,
    request_json: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let request: Request = serde_json::from_str(request_json).map_err(invalid)?;
    let input = request.input()?;
    let solved = py.detach(|| manski_bounds(&input)).map_err(kernel_error)?;
    let tightened = solved.tightened_bounds.as_ref();
    let payload = json!({
        "schema_version": 1,
        "method": "manski_four_conditional_means_v1",
        "provider": {
            "name": "voiage",
            "version": env!("CARGO_PKG_VERSION"),
            "source_revision": env!("VOIAGE_SOURCE_REVISION"),
            "source_tree_git_oid": env!("VOIAGE_SOURCE_TREE_GIT_OID"),
            "source_dirty": env!("VOIAGE_SOURCE_DIRTY") == "true",
            "source_state_sha256": env!("VOIAGE_SOURCE_STATE_SHA256"),
            "build_id": env!("VOIAGE_BUILD_ID")
        },
        "precision": "exact_rational",
        "outcome_unit": request.outcome_unit,
        "protected": false,
        "public_promotion_hold": request.public_promotion_hold,
        "publication_authorised": false,
        "scientific_acceptance": false,
        "epistemic_class": "partial_id_bound",
        "status": if tightened.is_some() { "feasible" } else { "incompatible_assumptions" },
        "treated_share": fraction(&input.treated_share),
        "outcome_support": [fraction(&input.y_min), fraction(&input.y_max)],
        "missingness_shares": [fraction(&input.p_missing_treated), fraction(&input.p_missing_control)],
        "assume_mtr": request.assume_mtr,
        "assume_mts": request.assume_mts,
        "worst_case_bounds": solved.worst_case_bounds.each_ref().map(fraction),
        "worst_case_width": fraction(&(&solved.worst_case_bounds[1] - &solved.worst_case_bounds[0])),
        "tightened_bounds": tightened.map(|bounds| bounds.each_ref().map(fraction)),
        "tightened_width": tightened.map(|bounds| fraction(&(&bounds[1] - &bounds[0]))),
        "suppressed_coerced_to_zero": false,
        "limitations": [
            "Identification is restricted to the declared support, missingness and treatment assumptions.",
            "Computation does not establish empirical scientific acceptance or publication authorisation."
        ],
        "digest_algorithm": "rfc8785-sha256-v1"
    });
    let (result, canonical) = result_to_dict(py, &payload)?;
    result.set_item("content_digest", sha256_hex(&canonical))?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::{exact, Parameter};

    #[test]
    fn rejects_noncanonical_and_zero_denominator_tokens() {
        for (numerator, denominator) in [
            ("0", "0"),
            ("0", "00"),
            ("1", "-1"),
            ("+1", "1"),
            ("01", "1"),
            ("-0", "1"),
            ("1", "01"),
            ("2", "4"),
            ("1.0", "1"),
            ("NaN", "1"),
            ("", "1"),
            ("1", ""),
        ] {
            let parameter = Parameter {
                parameter_id: "y_min".into(),
                numerator: numerator.into(),
                denominator: denominator.into(),
            };
            assert!(exact(&parameter, "y_min").is_err());
        }
    }

    #[test]
    fn accepts_canonical_fractions_and_checks_ids_and_size() {
        let mut parameter = Parameter {
            parameter_id: "y_min".into(),
            numerator: "-7".into(),
            denominator: "13".into(),
        };
        assert_eq!(exact(&parameter, "y_min").unwrap().to_string(), "-7/13");
        assert!(exact(&parameter, "y_max").is_err());
        parameter.numerator = "1".repeat(1025);
        assert!(exact(&parameter, "y_min").is_err());
        parameter.numerator = "0".into();
        parameter.denominator = "1".into();
        assert_eq!(exact(&parameter, "y_min").unwrap().to_string(), "0");
    }
}
