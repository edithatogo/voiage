//! Interrupted EVPI execution must resume without changing the result.
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use voiage_diagnostics::{
    CancellationToken, CheckpointIdentity, CheckpointStore, ExecutionCheckpoint,
};
use voiage_domain::SampleMatrix;
use voiage_numerics::{evpi, evpi_resumable, ResumableEvpiOutcome};

#[test]
fn interrupted_evpi_resumes_and_rejects_changed_input() {
    let input =
        SampleMatrix::try_from(vec![vec![10.0, 1.0], vec![2.0, 8.0], vec![4.0, 5.0]]).unwrap();
    let changed =
        SampleMatrix::try_from(vec![vec![10.0, 1.0], vec![2.0, 9.0], vec![4.0, 5.0]]).unwrap();
    let directory = std::env::temp_dir().join(format!("voiage-evpi-resume-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let store = CheckpointStore::new(directory.join("checkpoint.bin"));
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    let cancellation = CancellationToken::new();
    let partial = evpi_resumable(&input, &store, &identity, 2, 2, &cancellation, false).unwrap();
    assert!(matches!(
        partial,
        ResumableEvpiOutcome::Partial { evaluations: 2 }
    ));
    let (original_checkpoint, original_payload) = store.load_with_payload(4096).unwrap();
    let invalid_identity =
        CheckpointIdentity::new("x".repeat(1_048_577), "deterministic", "evpi").unwrap();
    assert!(evpi_resumable(
        &input,
        &store,
        &invalid_identity,
        3,
        1,
        &cancellation,
        false
    )
    .is_err());
    assert_eq!(
        store.load_with_payload(4096).unwrap(),
        (original_checkpoint.clone(), original_payload.clone())
    );
    let mut wrong_replay = original_checkpoint.clone();
    wrong_replay.replay.cpu_tolerance_bits = 1.0_f64.to_bits();
    store
        .save_with_payload(&wrong_replay, &original_payload)
        .unwrap();
    assert!(evpi_resumable(&input, &store, &identity, 3, 2, &cancellation, true).is_err());
    store
        .save_with_payload(&original_checkpoint, &original_payload)
        .unwrap();
    let mut forged_batches = original_checkpoint.clone();
    forged_batches.completed_batches = u64::MAX;
    store
        .save_with_payload(&forged_batches, &original_payload)
        .unwrap();
    assert!(evpi_resumable(&input, &store, &identity, 3, 2, &cancellation, true).is_err());
    store
        .save_with_payload(&original_checkpoint, &original_payload)
        .unwrap();
    let mut forged_payload = original_payload.clone();
    forged_payload[0] ^= 1;
    let mut forged_digest = String::from("sha256:");
    for byte in Sha256::digest(&forged_payload) {
        write!(forged_digest, "{byte:02x}").unwrap();
    }
    let mut forged_checkpoint = original_checkpoint.clone();
    forged_checkpoint.payload_digest = forged_digest;
    store
        .save_with_payload(&forged_checkpoint, &forged_payload)
        .unwrap();
    assert!(evpi_resumable(&input, &store, &identity, 3, 2, &cancellation, true).is_err());
    store
        .save_with_payload(&original_checkpoint, &original_payload)
        .unwrap();
    let stopped = CancellationToken::new();
    stopped.cancel();
    assert!(matches!(
        evpi_resumable(&input, &store, &identity, 3, 2, &stopped, true).unwrap(),
        ResumableEvpiOutcome::Cancelled { evaluations: 2 }
    ));
    assert_eq!(
        store.load_with_payload(4096).unwrap(),
        (original_checkpoint, original_payload)
    );
    assert!(evpi_resumable(&changed, &store, &identity, 3, 2, &cancellation, true).is_err());
    let resumed = evpi_resumable(&input, &store, &identity, 3, 2, &cancellation, true).unwrap();
    let ResumableEvpiOutcome::Complete { value, evaluations } = resumed else {
        panic!("expected complete result")
    };
    assert_eq!(evaluations, 3);
    assert!((value - evpi(&input).unwrap()).abs() <= 1e-12);
    assert!(matches!(
        evpi_resumable(&input, &store, &identity, 3, 2, &stopped, true).unwrap(),
        ResumableEvpiOutcome::Cancelled { evaluations: 3 }
    ));
    std::fs::remove_file(directory.join("checkpoint.bin")).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn zero_budget_and_cancellation_never_complete() {
    let input = SampleMatrix::try_from(vec![vec![10.0, 1.0], vec![2.0, 8.0]]).unwrap();
    let directory =
        std::env::temp_dir().join(format!("voiage-evpi-boundary-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let store = CheckpointStore::new(directory.join("checkpoint.bin"));
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    let token = CancellationToken::new();
    assert!(matches!(
        evpi_resumable(&input, &store, &identity, 0, 1, &token, false).unwrap(),
        ResumableEvpiOutcome::Partial { evaluations: 0 }
    ));
    assert_eq!(store.load_with_payload(0).unwrap().0.evaluations, 0);
    token.cancel();
    assert!(matches!(
        evpi_resumable(&input, &store, &identity, 2, 1, &token, false).unwrap(),
        ResumableEvpiOutcome::Cancelled { evaluations: 0 }
    ));
    assert_eq!(store.load_with_payload(0).unwrap().0.evaluations, 0);
    std::fs::remove_file(directory.join("checkpoint.bin")).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn new_zero_budget_run_does_not_inherit_stale_checkpoint() {
    let directory = std::env::temp_dir().join(format!("voiage-evpi-stale-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let store = CheckpointStore::new(directory.join("checkpoint.bin"));
    let input = SampleMatrix::try_from(vec![vec![10.0, 1.0], vec![2.0, 8.0]]).unwrap();
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    let token = CancellationToken::new();
    assert!(matches!(
        evpi_resumable(&input, &store, &identity, 1, 1, &token, false).unwrap(),
        ResumableEvpiOutcome::Partial { evaluations: 1 }
    ));
    assert!(matches!(
        evpi_resumable(&input, &store, &identity, 0, 1, &token, false).unwrap(),
        ResumableEvpiOutcome::Partial { evaluations: 0 }
    ));
    assert!(matches!(
        evpi_resumable(&input, &store, &identity, 0, 1, &token, true).unwrap(),
        ResumableEvpiOutcome::Partial { evaluations: 0 }
    ));
    std::fs::remove_file(directory.join("checkpoint.bin")).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn oversized_checkpoint_is_rejected_before_execution() {
    let input = SampleMatrix::try_from(vec![vec![1.0; 8_388_608]]).unwrap();
    let directory = std::env::temp_dir().join(format!("voiage-evpi-limit-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let store = CheckpointStore::new(directory.join("checkpoint.bin"));
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    let result = evpi_resumable(
        &input,
        &store,
        &identity,
        1,
        1,
        &CancellationToken::new(),
        false,
    );
    assert!(result.unwrap_err().contains("memory limit"));
    assert!(!directory.join("checkpoint.bin").exists());
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn excessive_strategy_vector_overhead_is_rejected() {
    let input = SampleMatrix::try_from(vec![vec![1.0; 7_000_000]]).unwrap();
    let directory =
        std::env::temp_dir().join(format!("voiage-evpi-overhead-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let store = CheckpointStore::new(directory.join("checkpoint.bin"));
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    let result = evpi_resumable(
        &input,
        &store,
        &identity,
        1,
        1,
        &CancellationToken::new(),
        false,
    );
    assert!(result.unwrap_err().contains("working memory estimate"));
    assert!(!directory.join("checkpoint.bin").exists());
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn resumed_evpi_matches_existing_reduction_for_varied_scales() {
    let directory = std::env::temp_dir().join(format!("voiage-evpi-scales-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("checkpoint.bin");
    let store = CheckpointStore::new(&path);
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    for scale in [1e-200, 1.0, 1e200] {
        let input = SampleMatrix::try_from(vec![
            vec![10.0 * scale, scale],
            vec![2.0 * scale, 8.0 * scale],
            vec![-3.0 * scale, 5.0 * scale],
        ])
        .unwrap();
        let token = CancellationToken::new();
        assert!(matches!(
            evpi_resumable(&input, &store, &identity, 1, 1, &token, false).unwrap(),
            ResumableEvpiOutcome::Partial { evaluations: 1 }
        ));
        let outcome = evpi_resumable(&input, &store, &identity, 3, 1, &token, true).unwrap();
        let ResumableEvpiOutcome::Complete { value, .. } = outcome else {
            panic!("expected completion")
        };
        assert_eq!(value.to_bits(), evpi(&input).unwrap().to_bits());
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn resumed_evpi_preserves_common_offsets_and_subnormal_values() {
    let directory =
        std::env::temp_dir().join(format!("voiage-evpi-offsets-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("checkpoint.bin");
    let store = CheckpointStore::new(&path);
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    for repeats in [1, 10, 20, 100] {
        for (left, right, difference) in [
            (0.0, 0.0, 2.0),
            (1e16, 1e16, 2.0),
            (-1e16, -1e16, 2.0),
            (1e16, -1e16, 2.0),
            (0.0, 0.0, f64::from_bits(2)),
        ] {
            let values = (0..repeats)
                .flat_map(|_| {
                    [
                        vec![left, left + difference],
                        vec![right + difference, right],
                    ]
                })
                .collect::<Vec<_>>();
            let input = SampleMatrix::try_from(values).unwrap();
            let count = u64::try_from(input.shape()[0]).unwrap();
            let token = CancellationToken::new();
            assert!(matches!(
                evpi_resumable(&input, &store, &identity, 1, 1, &token, false).unwrap(),
                ResumableEvpiOutcome::Partial { evaluations: 1 }
            ));
            let outcome =
                evpi_resumable(&input, &store, &identity, count, 3, &token, true).unwrap();
            let ResumableEvpiOutcome::Complete { value, evaluations } = outcome else {
                panic!("expected completion")
            };
            assert_eq!(evaluations, count);
            assert_eq!(value.to_bits(), (difference / 2.0).to_bits());
            assert_eq!(value.to_bits(), evpi(&input).unwrap().to_bits());
            assert!(store
                .load_with_payload(64 * 1024)
                .unwrap()
                .0
                .identity
                .algorithm
                .ends_with(":evpi-expected-regret-v2"));
        }
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

/// Write the prior provider's documented v1 progress format independently.
fn save_legacy_progress(input: &SampleMatrix, completed: usize, store: &CheckpointStore) {
    let [rows, columns] = input.shape();
    let mut input_digest = Sha256::new();
    input_digest.update(u64::try_from(rows).unwrap().to_le_bytes());
    input_digest.update(u64::try_from(columns).unwrap().to_le_bytes());
    for row in input.rows() {
        for value in row {
            input_digest.update(value.to_bits().to_le_bytes());
        }
    }
    let mut model_input = String::from("model:");
    for byte in input_digest.finalize() {
        write!(model_input, "{byte:02x}").unwrap();
    }
    let identity =
        CheckpointIdentity::new(model_input, "deterministic", "evpi:evpi-sorted-v1").unwrap();
    let divisor = f64::from(u32::try_from(rows).unwrap());
    let mut payload = Vec::new();
    for row in input.rows().take(completed) {
        let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for value in row.iter().copied().chain(std::iter::once(maximum)) {
            payload.extend_from_slice(&(value / divisor).to_bits().to_le_bytes());
        }
    }
    let mut payload_digest = String::from("sha256:");
    for byte in Sha256::digest(&payload) {
        write!(payload_digest, "{byte:02x}").unwrap();
    }
    let checkpoint = ExecutionCheckpoint::new(
        identity,
        u64::try_from(completed).unwrap(),
        u64::try_from(completed).unwrap(),
        payload_digest,
    )
    .unwrap();
    store.save_with_payload(&checkpoint, &payload).unwrap();
}

#[test]
fn legacy_progress_remains_valid_without_reinterpreting_rounded_contributions() {
    let directory = std::env::temp_dir().join(format!("voiage-evpi-legacy-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("checkpoint.bin");
    let store = CheckpointStore::new(&path);
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    for (offset, difference) in [(1e16, 2.0), (0.0, f64::from_bits(2))] {
        let input = SampleMatrix::try_from(
            (0..10)
                .flat_map(|_| {
                    [
                        vec![offset, offset + difference],
                        vec![offset + difference, offset],
                    ]
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        for completed in [3, 20] {
            save_legacy_progress(&input, completed, &store);
            let original_bytes = std::fs::read(&path).unwrap();
            let original_payload = store.load_with_payload(4096).unwrap().1;
            let token = CancellationToken::new();
            assert!(evpi_resumable(&input, &store, &identity, 2, 1, &token, true).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
            let stopped = CancellationToken::new();
            stopped.cancel();
            assert!(matches!(
                evpi_resumable(&input, &store, &identity, 20, 1, &stopped, true).unwrap(),
                ResumableEvpiOutcome::Cancelled { .. }
            ));
            assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
            let outcome = evpi_resumable(&input, &store, &identity, 20, 1, &token, true).unwrap();
            let ResumableEvpiOutcome::Complete { value, evaluations } = outcome else {
                panic!("expected completion")
            };
            assert_eq!(evaluations, 20);
            assert_eq!(value.to_bits(), (difference / 2.0).to_bits());
            let (checkpoint, payload) = store.load_with_payload(4096).unwrap();
            assert!(payload.starts_with(&original_payload));
            if completed == 20 {
                assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
            } else {
                assert_eq!(
                    checkpoint.identity.algorithm,
                    "evpi:evpi-expected-regret-v2"
                );
            }
        }
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn final_range_refusal_preserves_the_completed_checkpoint() {
    let input = SampleMatrix::try_from(
        (0..4)
            .map(|i| {
                (0..4)
                    .map(|j| if i == j { f64::MAX } else { -f64::MAX })
                    .collect()
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let directory = std::env::temp_dir().join(format!("voiage-evpi-range-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("checkpoint.bin");
    let store = CheckpointStore::new(&path);
    let identity = CheckpointIdentity::new("model", "deterministic", "evpi").unwrap();
    let token = CancellationToken::new();
    assert!(
        evpi_resumable(&input, &store, &identity, 4, 2, &token, false)
            .unwrap_err()
            .contains("non-finite")
    );
    assert_eq!(store.load_with_payload(4096).unwrap().0.evaluations, 4);
    let bytes = std::fs::read(&path).unwrap();
    assert!(
        evpi_resumable(&input, &store, &identity, 4, 2, &token, true)
            .unwrap_err()
            .contains("non-finite")
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}
