//! Known-answer and independent four-mean controls for exact Manski bounds.

use voiage_domain::BigRational;
use voiage_numerics::{manski_bounds, ManskiInput, MonotoneTreatmentResponse};

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn input() -> ManskiInput {
    ManskiInput {
        y_treated_obs: q(1, 4),
        y_control_obs: q(3, 8),
        treated_share: q(400_000_001, 2_000_000_000),
        y_min: q(0, 1),
        y_max: q(1, 1),
        p_missing_treated: q(1, 5),
        p_missing_control: q(1, 10),
        assume_mtr: Some(MonotoneTreatmentResponse::Nonnegative),
        assume_mts: true,
    }
}

#[test]
fn exact_bounds_preserve_decimal_contradictions_and_translation() {
    let mut case = input();
    for shift in [0, 1_000_000_000, -1_000_000_000] {
        let mut translated = case.clone();
        let offset = q(shift, 1);
        translated.y_treated_obs += &offset;
        translated.y_control_obs += &offset;
        translated.y_min += &offset;
        translated.y_max += &offset;
        let result = manski_bounds(&translated).unwrap();
        assert_eq!(result.tightened_bounds, Some([q(0, 1), q(1, 16)]));
    }
    case.y_treated_obs = q(1, 2);
    case.y_control_obs = q(5_000_000_000_001, 10_000_000_000_000);
    case.p_missing_treated = q(0, 1);
    case.p_missing_control = q(0, 1);
    assert!(manski_bounds(&case).unwrap().tightened_bounds.is_none());
    case.y_control_obs = q(1, 2);
    assert_eq!(
        manski_bounds(&case).unwrap().tightened_bounds,
        Some([q(0, 1), q(0, 1)])
    );
}

fn allowed_means(case: &ManskiInput, means: [&BigRational; 4]) -> bool {
    let [a, b, c, d] = means;
    let mtr = match case.assume_mtr {
        Some(MonotoneTreatmentResponse::Nonnegative) => a >= d && c >= b,
        Some(MonotoneTreatmentResponse::Nonpositive) => a <= d && c <= b,
        None => true,
    };
    mtr && (!case.assume_mts || (a >= c && d >= b))
}

fn vertex_bounds(case: &ManskiInput) -> Option<[BigRational; 2]> {
    // Vertices of an interval box with coordinate-order inequalities occur at
    // its interval endpoints. Enumerate those means, not the closed-form ATE.
    let support = |observed: &BigRational, missing: &BigRational| {
        [&case.y_min, &case.y_max].map(|edge| (q(1, 1) - missing) * observed + missing * edge)
    };
    let a = support(&case.y_treated_obs, &case.p_missing_treated);
    let b = support(&case.y_control_obs, &case.p_missing_control);
    let mut levels = vec![
        case.y_min.clone(),
        case.y_max.clone(),
        a[0].clone(),
        a[1].clone(),
        b[0].clone(),
        b[1].clone(),
    ];
    levels.sort();
    levels.dedup();
    let mut values = Vec::new();
    for aa in levels
        .iter()
        .filter(|value| **value >= a[0] && **value <= a[1])
    {
        for bb in levels
            .iter()
            .filter(|value| **value >= b[0] && **value <= b[1])
        {
            for cc in &levels {
                for dd in &levels {
                    if allowed_means(case, [aa, bb, cc, dd]) {
                        values.push(
                            &case.treated_share * (aa - dd)
                                + (q(1, 1) - &case.treated_share) * (cc - bb),
                        );
                    }
                }
            }
        }
    }
    values
        .iter()
        .min()
        .zip(values.iter().max())
        .map(|(lo, hi)| [lo.clone(), hi.clone()])
}

#[test]
fn matches_independent_four_mean_vertices() {
    let mut compared = 0;
    let mut incompatible = 0;
    for treated in [-2, 1, 4] {
        for control in [-2, 1, 4] {
            for missing_treated in [q(0, 1), q(1, 4)] {
                for missing_control in [q(0, 1), q(1, 2)] {
                    for share in [q(1, 4), q(3, 4)] {
                        let mut case = ManskiInput {
                            y_min: q(-2, 1),
                            y_max: q(4, 1),
                            y_treated_obs: q(treated, 1),
                            y_control_obs: q(control, 1),
                            p_missing_treated: missing_treated.clone(),
                            p_missing_control: missing_control.clone(),
                            treated_share: share,
                            ..input()
                        };
                        for mtr in [
                            None,
                            Some(MonotoneTreatmentResponse::Nonnegative),
                            Some(MonotoneTreatmentResponse::Nonpositive),
                        ] {
                            for mts in [false, true] {
                                case.assume_mtr = mtr;
                                case.assume_mts = mts;
                                let expected = vertex_bounds(&case);
                                incompatible += usize::from(expected.is_none());
                                assert_eq!(
                                    manski_bounds(&case).unwrap().tightened_bounds,
                                    expected
                                );
                                compared += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(compared, 432);
    assert!(incompatible > 0);
}

#[test]
fn rejects_invalid_support_missingness_and_rational_values() {
    let original = input();
    let mut cases = Vec::new();
    for share in [q(-1, 1), q(0, 1), q(1, 1), q(2, 1)] {
        cases.push(ManskiInput {
            treated_share: share,
            ..original.clone()
        });
    }
    for missing in [q(-1, 1), q(1, 1), q(2, 1)] {
        cases.push(ManskiInput {
            p_missing_treated: missing.clone(),
            ..original.clone()
        });
        cases.push(ManskiInput {
            p_missing_control: missing,
            ..original.clone()
        });
    }
    cases.push(ManskiInput {
        y_min: q(1, 1),
        ..original.clone()
    });
    cases.push(ManskiInput {
        y_treated_obs: q(2, 1),
        ..original.clone()
    });
    cases.push(ManskiInput {
        y_control_obs: q(-1, 1),
        ..original.clone()
    });
    cases.push(ManskiInput {
        y_max: BigRational::new_raw(1.into(), 0.into()),
        ..original
    });
    for case in cases {
        assert!(manski_bounds(&case).is_err());
    }
}
