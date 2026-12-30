use voiage_domain::SampleMatrix;

use crate::NumericalInputError;

#[inline]
pub(crate) fn neumaier_step(sum: f64, compensation: f64, value: f64) -> (f64, f64) {
    let total = sum + value;
    let updated_comp = if sum.abs() >= value.abs() {
        compensation + ((sum - total) + value)
    } else {
        compensation + ((value - total) + sum)
    };
    (total, updated_comp)
}

/// Computes expected value of perfect information from `[sample][strategy]`
/// net-benefit values.
///
/// # Errors
///
/// The matrix is validated by [`SampleMatrix`]. Returns an error if the sample
/// count or EVPI exceeds the finite `f64` numerical range.
pub fn evpi(net_benefit: &SampleMatrix) -> Result<f64, NumericalInputError> {
    let [sample_count, strategy_count] = net_benefit.shape();
    let divisor = f64::from(u32::try_from(sample_count).map_err(|_| {
        NumericalInputError::invalid(
            "net_benefit",
            "sample count exceeds the supported numerical range",
        )
    })?);
    // EVPI = min_d E[max_j NB_j - NB_d]. Subtract within a state before
    // reducing: separately rounded absolute means can lose a small EVPI.
    // Normalize each strategy's nonnegative regrets to preserve both very
    // small means and finite means whose unscaled sum would overflow.
    let mut maxima = vec![0.0_f64; strategy_count];
    let mut halved = vec![false; strategy_count];
    for row in net_benefit.rows() {
        let row_maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (strategy_index, value) in row.iter().copied().enumerate() {
            let regret = row_maximum - value;
            let scaled_regret = if regret.is_finite() {
                if halved[strategy_index] {
                    0.5 * regret
                } else {
                    regret
                }
            } else {
                // Opposite-sign finite inputs may have an unrepresentable
                // difference even when their mean regret remains finite.
                if !halved[strategy_index] {
                    maxima[strategy_index] *= 0.5;
                    halved[strategy_index] = true;
                }
                0.5 * row_maximum - 0.5 * value
            };
            maxima[strategy_index] = maxima[strategy_index].max(scaled_regret);
        }
    }
    if maxima.contains(&0.0) {
        return Ok(0.0);
    }
    let scales: Vec<_> = maxima
        .into_iter()
        .map(|maximum| {
            let bits = maximum.to_bits();
            let exponent = bits & 0x7ff0_0000_0000_0000;
            // Power-of-two normalization adds no ordinary division rounding.
            f64::from_bits(if exponent == 0 {
                1_u64 << (63 - bits.leading_zeros())
            } else {
                exponent
            })
        })
        .collect();

    let mut sums = vec![(0.0_f64, 0.0_f64); strategy_count];
    for row in net_benefit.rows() {
        let row_maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (strategy_index, value) in row.iter().copied().enumerate() {
            let regret = row_maximum - value;
            let scaled_regret = if halved[strategy_index] {
                if regret.is_finite() {
                    0.5 * regret
                } else {
                    0.5 * row_maximum - 0.5 * value
                }
            } else {
                regret
            };
            let (sum, compensation) = sums[strategy_index];
            sums[strategy_index] =
                neumaier_step(sum, compensation, scaled_regret / scales[strategy_index]);
        }
    }
    let mut result = f64::INFINITY;
    for (strategy_index, (sum, compensation)) in sums.into_iter().enumerate() {
        let mean = ((sum + compensation) / divisor) * scales[strategy_index];
        let mean = if halved[strategy_index] {
            2.0 * mean
        } else {
            mean
        };
        // A dominated strategy's mean regret may exceed f64 while another
        // strategy still has a finite mean regret and therefore finite EVPI.
        result = result.min(mean);
    }
    if !result.is_finite() {
        return Err(NumericalInputError::invalid(
            "net_benefit",
            "expected value of perfect information is non-finite",
        ));
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::evpi;
    use voiage_domain::SampleMatrix;

    fn matrix(values: Vec<Vec<f64>>) -> SampleMatrix {
        values.try_into().expect("valid matrix")
    }

    fn registered_tests_are_live(
        value: &serde_json::Value,
        listing: &str,
        ignored: &str,
    ) -> Result<(), String> {
        if value["schema_version"] != "1.0" {
            return Err("unsupported case register".into());
        }
        let cases = value["independent_references"]
            .as_array()
            .filter(|cases| !cases.is_empty())
            .ok_or("case list must not be empty")?;
        let live: std::collections::HashSet<_> = listing
            .lines()
            .filter_map(|line| line.strip_suffix(": test"))
            .collect();
        let ignored: std::collections::HashSet<_> = ignored
            .lines()
            .filter_map(|line| line.strip_suffix(": test"))
            .collect();
        for case in cases {
            let id = case["case_id"]
                .as_str()
                .filter(|id| !id.is_empty())
                .ok_or("missing case id")?;
            let target = case["implementation_test"]
                .as_str()
                .ok_or("missing test target")?;
            let name = target
                .strip_prefix("rust/crates/voiage-numerics/src/evpi.rs::")
                .filter(|name| !name.is_empty() && !name.contains("::"))
                .ok_or_else(|| format!("unsupported test target: {target}"))?;
            let qualified = format!("evpi::tests::{name}");
            if !live.contains(qualified.as_str()) || ignored.contains(qualified.as_str()) {
                return Err(format!("case {id} names missing test {qualified}"));
            }
        }
        Ok(())
    }

    #[test]
    fn numerical_case_register_names_compiled_tests() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        if !root.join("rust/Cargo.toml").is_file() {
            // Published standalone crates do not contain the repository register.
            eprintln!("repository case register unavailable in standalone crate");
            return;
        }
        let candidates = ["tracks", "archive"].map(|location| {
            root.join("conductor")
                .join(location)
                .join("agent_safe_engineering_20260907/numerical-case-register.json")
        });
        let present: Vec<_> = candidates.iter().filter(|path| path.is_file()).collect();
        assert_eq!(
            present.len(),
            1,
            "exactly one active or archived numerical case register must be present"
        );
        let bytes = std::fs::read(present[0]).expect("numerical case register must be readable");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON register");
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .arg("--list")
            .output()
            .expect("enumerate compiled tests");
        assert!(output.status.success(), "test enumeration failed");
        let listing = String::from_utf8(output.stdout).expect("UTF-8 test listing");
        let ignored = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--list", "--ignored"])
            .output()
            .expect("enumerate ignored tests");
        assert!(ignored.status.success(), "ignored test enumeration failed");
        let ignored = String::from_utf8(ignored.stdout).expect("UTF-8 ignored test listing");
        registered_tests_are_live(&value, &listing, &ignored)
            .expect("every registered case must name a live test");
    }

    #[test]
    fn numerical_case_register_rejects_missing_and_malformed_targets() {
        let case = serde_json::json!({"schema_version": "1.0", "independent_references": [{
            "case_id": "example", "implementation_test": "rust/crates/voiage-numerics/src/evpi.rs::exists"
        }]});
        assert!(registered_tests_are_live(&case, "evpi::tests::exists: test\n", "").is_ok());
        assert!(registered_tests_are_live(&case, "evpi::tests::other: test\n", "").is_err());
        assert!(registered_tests_are_live(&case, "evpi::tests::exists: benchmark\n", "").is_err());
        assert!(
            registered_tests_are_live(
                &case,
                "evpi::tests::exists: test\n",
                "evpi::tests::exists: test\n"
            )
            .is_err()
        );
        let mut wrong_path = case;
        wrong_path["independent_references"][0]["implementation_test"] =
            "elsewhere.rs::exists".into();
        assert!(registered_tests_are_live(&wrong_path, "evpi::tests::exists: test\n", "").is_err());
    }

    #[test]
    fn affine_invariance_holds_for_constant_shift_and_positive_scaling() {
        let base = matrix(vec![vec![1.0, 3.0], vec![4.0, 2.0], vec![5.0, 6.0]]);
        let shifted = matrix(vec![vec![11.0, 13.0], vec![14.0, 12.0], vec![15.0, 16.0]]);
        let scaled = matrix(vec![vec![2.0, 6.0], vec![8.0, 4.0], vec![10.0, 12.0]]);
        let baseline = evpi(&base).expect("baseline");
        assert!(
            (evpi(&shifted).expect("shifted") - baseline).abs() < 1.0e-12 * baseline.max(1.0),
            "baseline={baseline:?} shifted={:?}",
            evpi(&shifted)
        );
        assert!(
            (evpi(&scaled).expect("scaled") - 2.0 * baseline).abs() < 1.0e-12 * baseline.max(1.0)
        );
    }

    #[test]
    fn matrix_contract_rejects_non_finite_inputs_before_evaluation() {
        assert!(SampleMatrix::try_from(vec![vec![1.0, f64::NAN]]).is_err());
        assert!(SampleMatrix::try_from(vec![vec![1.0, f64::INFINITY]]).is_err());
    }

    #[test]
    fn represented_common_offsets_and_repeated_support_preserve_exact_evpi() {
        for [left, right] in [[0.0, 0.0], [1e16, 1e16], [-1e16, -1e16], [1e16, -1e16]] {
            for repeats in [1, 10, 20, 100] {
                let rows = [vec![left, left + 2.0], vec![right + 2.0, right]];
                let values = matrix(rows.iter().cycle().take(2 * repeats).cloned().collect());
                assert_eq!(evpi(&values).expect("finite EVPI"), 1.0);
            }
        }
    }

    #[test]
    fn repeated_support_preserves_representable_subnormal_evpi() {
        let unit = f64::from_bits(1);
        for repeats in [1, 10, 100] {
            let rows = [vec![0.0, 2.0 * unit], vec![2.0 * unit, 0.0]];
            let values = matrix(rows.iter().cycle().take(2 * repeats).cloned().collect());
            assert_eq!(evpi(&values).expect("representable subnormal EVPI"), unit);
        }
    }

    #[test]
    fn overflowing_individual_regrets_can_have_finite_means() {
        let values = matrix(vec![vec![1e308, -1e308], vec![-1e308, 1e308]]);
        assert_eq!(evpi(&values).expect("finite mean regret"), 1e308);
        let dominated = matrix(vec![vec![f64::MAX, -f64::MAX]; 20]);
        assert_eq!(evpi(&dominated).expect("zero EVPI"), 0.0);
    }

    #[test]
    fn unrepresentable_evpi_is_refused() {
        let values = matrix(
            (0..4)
                .map(|i| {
                    (0..4)
                        .map(|j| if i == j { f64::MAX } else { -f64::MAX })
                        .collect()
                })
                .collect(),
        );
        assert!(evpi(&values).is_err());
    }

    #[test]
    fn extreme_finite_scale_preserves_the_analytic_evpi() {
        let scale = 0.75 * f64::MAX;
        let values = matrix(vec![vec![scale, 0.0], [0.5 * scale, scale].to_vec()]);
        let expected = 0.25 * scale;
        let actual = evpi(&values).expect("finite extreme-scale result");
        assert!(
            (actual - expected).abs() / expected < 1.0e-12,
            "actual={actual:?} expected={expected:?}"
        );
    }

    #[test]
    fn large_magnitude_translation_preserves_the_analytic_reference() {
        let base = matrix(vec![vec![1.0e300, 1.1e300], vec![1.2e300, 1.05e300]]);
        let shifted = matrix(vec![
            vec![1.000_000_000_1e300, 1.100_000_000_1e300],
            vec![1.200_000_000_1e300, 1.050_000_000_1e300],
        ]);
        let baseline = evpi(&base).expect("finite large-magnitude result");
        let translated = evpi(&shifted).expect("translated large-magnitude result");
        assert!(baseline.is_finite() && baseline > 0.0);
        assert!((translated - baseline).abs() / baseline < 1.0e-10);
    }
}
