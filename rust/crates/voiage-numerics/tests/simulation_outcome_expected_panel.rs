//! Independent expected-panel and two-domain EVPI references for issue #1221.

use std::collections::BTreeMap;
use voiage_domain::{
    DrawIdentity, OutcomeRecordInput, ParameterSampleInput, ProducerProvenanceInput,
    SimulationOutcomeInventoryError, SimulationOutcomeProfileInput,
    ValidatedSimulationOutcomeProfile, ValueDeclarationInput,
    SIMULATION_OUTCOME_PROFILE_VERSION_V1,
};
use voiage_numerics::simulation_outcome_evpi;

const RV: &str = "synthetic.rv.scenario-a.rep-a.provider.all.v1";
const DE: &str = "synthetic.de.scenario-b.rep-a.provider.regional.v1";
const TOLERANCE: f64 = 1e-12;

fn strategies() -> Vec<String> {
    vec!["reference".into(), "alternative".into()]
}

fn inventory(namespace: &str, draws: &[(&str, f64)]) -> Vec<(DrawIdentity, f64)> {
    draws
        .iter()
        .map(|(key, weight)| (DrawIdentity::new(namespace, key).unwrap(), *weight))
        .collect()
}

fn profile(
    namespace: &str,
    semantics: &str,
    rows: &[(&str, f64, f64, f64)],
) -> SimulationOutcomeProfileInput {
    let strategy_ids = strategies();
    let mut outcomes = Vec::new();
    for &(draw, reference, alternative, weight) in rows {
        for (strategy_id, value) in strategy_ids.iter().zip([reference, alternative]) {
            outcomes.push(OutcomeRecordInput {
                draw_namespace: namespace.into(),
                draw_key: draw.into(),
                strategy_id: strategy_id.clone(),
                value,
                weight,
                declaration: None,
            });
        }
    }
    SimulationOutcomeProfileInput {
        profile_version: SIMULATION_OUTCOME_PROFILE_VERSION_V1.into(),
        provenance: ProducerProvenanceInput {
            producer_id: "synthetic-research-reference".into(),
            producer_version: "1".into(),
            model_revision: "manual-oracle-v1".into(),
            valuation_source: "explicit-synthetic-net-benefit".into(),
            artifact_digest: "synthetic-fixture-not-a-producer-receipt".into(),
        },
        strategy_ids,
        value_declaration: ValueDeclarationInput {
            unit: "AUD".into(),
            perspective: "provider".into(),
            convention: "net_benefit".into(),
            objective: "maximize".into(),
            currency_price_year: Some("AUD-2026".into()),
            population_basis: Some("per-decision".into()),
            horizon: Some("one-period".into()),
            discounting_status: Some("not-discounted".into()),
        },
        weight_semantics: semantics.into(),
        draw_namespace: namespace.into(),
        outcomes,
        parameter_samples: None,
    }
}

fn rare_venomics() -> SimulationOutcomeProfileInput {
    // Dapane's published synthetic D1 fixture has costs 10,40 vs 20,80
    // and outcomes 1,2 vs 1.5,2.5. At an invented threshold of 40,
    // net benefits are [30,40] and [40,20]. This is a reference
    // projection, not a new execution of the producer.
    let mut input = profile(
        RV,
        "equal",
        &[("draw-a", 30.0, 40.0, 1.0), ("draw-b", 40.0, 20.0, 1.0)],
    );
    input.parameter_samples = Some(vec![
        ParameterSampleInput {
            draw_namespace: RV.into(),
            draw_key: "draw-b".into(),
            values: BTreeMap::from([("rate".into(), 60.0)]),
        },
        ParameterSampleInput {
            draw_namespace: RV.into(),
            draw_key: "draw-a".into(),
            values: BTreeMap::from([("rate".into(), 30.0)]),
        },
    ]);
    input
}

fn digital_equity() -> SimulationOutcomeProfileInput {
    profile(
        DE,
        "probability",
        &[
            ("d0", 100.0, 60.0, 0.25),
            ("d1", 20.0, 100.0, 0.5),
            ("d2", 50.0, 50.0, 0.25),
            ("d3-zero", 900.0, -900.0, 0.0),
        ],
    )
}

#[test]
fn rare_venomics_coherent_draws_preserve_parameters_and_evpi() {
    let mut input = rare_venomics();
    let expected = inventory(RV, &[("draw-b", 1.0), ("draw-a", 1.0)]);
    let validated = ValidatedSimulationOutcomeProfile::validate_expected_panel(
        &input,
        &strategies(),
        &expected,
    )
    .unwrap();
    assert_eq!(
        validated.payoff_matrix(),
        &[vec![30.0, 40.0], vec![40.0, 20.0]]
    );
    assert_eq!(
        validated.parameter_samples().unwrap().matrix(),
        &[vec![30.0], vec![60.0]]
    );
    let result = simulation_outcome_evpi(&validated).unwrap();
    // Perfect information 40, current best strategy mean 35.
    assert!((result.evpi() - 5.0).abs() <= TOLERANCE);
    input.outcomes.reverse();
    input.parameter_samples.as_mut().unwrap().reverse();
    let reordered = ValidatedSimulationOutcomeProfile::validate_expected_panel(
        &input,
        &strategies(),
        &expected,
    )
    .unwrap();
    assert_eq!(validated, reordered);
}

#[test]
fn digital_equity_weighted_draws_preserve_zero_weight_and_evpi() {
    let input = digital_equity();
    let expected = inventory(
        DE,
        &[("d0", 0.25), ("d1", 0.5), ("d2", 0.25), ("d3-zero", 0.0)],
    );
    let validated = ValidatedSimulationOutcomeProfile::validate_expected_panel(
        &input,
        &strategies(),
        &expected,
    )
    .unwrap();
    assert_eq!(validated.draw_weights(), &[0.25, 0.5, 0.25, 0.0]);
    // Perfect information 87.5, current best strategy mean 77.5.
    assert!((simulation_outcome_evpi(&validated).unwrap().evpi() - 10.0).abs() <= TOLERANCE);
    let mut missing = input;
    missing.outcomes.retain(|row| row.draw_key != "d3-zero");
    // Within-draw validation alone cannot see a disappeared zero-weight draw.
    assert!(ValidatedSimulationOutcomeProfile::validate(&missing).is_ok());
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(
            &missing,
            &strategies(),
            &expected
        ),
        Err(SimulationOutcomeInventoryError::DrawInventoryMismatch { .. })
    ));
}

#[test]
fn missing_entire_draw_and_missing_strategy_fail_without_denominator_repair() {
    let mut input = rare_venomics();
    let expected = inventory(RV, &[("draw-a", 1.0), ("draw-b", 1.0)]);
    input.outcomes.retain(|row| row.draw_key != "draw-b");
    input
        .parameter_samples
        .as_mut()
        .unwrap()
        .retain(|row| row.draw_key != "draw-b");
    assert!(ValidatedSimulationOutcomeProfile::validate(&input).is_ok());
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(
            &input,
            &strategies(),
            &expected
        ),
        Err(SimulationOutcomeInventoryError::DrawInventoryMismatch { .. })
    ));
    let mut input = rare_venomics();
    input.strategy_ids.pop();
    input.outcomes.retain(|row| row.strategy_id == "reference");
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(
            &input,
            &strategies(),
            &expected
        ),
        Err(SimulationOutcomeInventoryError::StrategyInventoryMismatch)
    ));
}

#[test]
fn inconsistent_prior_or_namespace_and_duplicate_inventory_fail_closed() {
    let input = digital_equity();
    let expected = inventory(
        DE,
        &[("d0", 0.25), ("d1", 0.5), ("d2", 0.25), ("d3-zero", 0.0)],
    );
    let mut reweighted = input.clone();
    for row in &mut reweighted.outcomes {
        if row.draw_key == "d0" {
            row.weight = 0.5;
        } else if row.draw_key == "d1" {
            row.weight = 0.25;
        }
    }
    assert!(ValidatedSimulationOutcomeProfile::validate(&reweighted).is_ok());
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(
            &reweighted,
            &strategies(),
            &expected
        ),
        Err(SimulationOutcomeInventoryError::DrawWeightMismatch(_))
    ));
    let mut duplicated = expected.clone();
    duplicated.push(expected[0].clone());
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(
            &input,
            &strategies(),
            &duplicated
        ),
        Err(SimulationOutcomeInventoryError::InvalidExpectedInventory)
    ));
    let wrong_scope = inventory(
        RV,
        &[("d0", 0.25), ("d1", 0.5), ("d2", 0.25), ("d3-zero", 0.0)],
    );
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(
            &input,
            &strategies(),
            &wrong_scope
        ),
        Err(SimulationOutcomeInventoryError::DrawInventoryMismatch { .. })
    ));
}

#[test]
fn independent_inventory_reports_exact_missing_and_surplus_keys() {
    let mut input = rare_venomics();
    let expected = inventory(RV, &[("draw-a", 1.0), ("draw-b", 1.0)]);
    for row in &mut input.outcomes {
        if row.draw_key == "draw-b" {
            row.draw_key = "unplanned".into();
        }
    }
    for row in input.parameter_samples.as_mut().unwrap() {
        if row.draw_key == "draw-b" {
            row.draw_key = "unplanned".into();
        }
    }
    assert_eq!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(
            &input,
            &strategies(),
            &expected
        ),
        Err(SimulationOutcomeInventoryError::DrawInventoryMismatch {
            missing: vec![DrawIdentity::new(RV, "draw-b").unwrap()],
            unexpected: vec![DrawIdentity::new(RV, "unplanned").unwrap()],
        })
    );
}

#[test]
fn invalid_inventory_and_existing_structural_errors_are_retained() {
    let input = rare_venomics();
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(&input, &strategies(), &[]),
        Err(SimulationOutcomeInventoryError::InvalidExpectedInventory)
    ));
    for weight in [-1.0, f64::NAN, f64::INFINITY] {
        let expected = inventory(RV, &[("draw-a", 1.0), ("draw-b", weight)]);
        assert!(matches!(
            ValidatedSimulationOutcomeProfile::validate_expected_panel(
                &input,
                &strategies(),
                &expected
            ),
            Err(SimulationOutcomeInventoryError::InvalidExpectedInventory)
        ));
    }
    let expected = inventory(RV, &[("draw-a", 1.0), ("draw-b", 1.0)]);
    let mut wrong_order = strategies();
    wrong_order.reverse();
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(&input, &wrong_order, &expected),
        Err(SimulationOutcomeInventoryError::StrategyInventoryMismatch)
    ));
    let mut incomplete = input;
    incomplete.outcomes.pop();
    assert!(matches!(
        ValidatedSimulationOutcomeProfile::validate_expected_panel(
            &incomplete,
            &strategies(),
            &expected
        ),
        Err(SimulationOutcomeInventoryError::Profile(_))
    ));
}
