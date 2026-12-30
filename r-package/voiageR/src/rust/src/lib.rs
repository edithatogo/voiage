//! Dependency-free Rust kernels linked into the `voiageR` source package.
//!
//! Deterministic `#![no_std]` vendored implementation aligned with
//! `rust/crates/voiage-numerics/src/{evpi,enbs}.rs` and verified by
//! `tests/test_q02_rust_authority_parity.py`.

#![no_std]

use core::{panic::PanicInfo, slice};

const OK: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;

#[inline]
fn neumaier_step(sum: f64, comp: f64, value: f64) -> (f64, f64) {
    let next = sum + value;
    let abs_sum = if sum < 0.0 { -sum } else { sum };
    let abs_val = if value < 0.0 { -value } else { value };
    let next_comp = if abs_sum >= abs_val {
        comp + ((sum - next) + value)
    } else {
        comp + ((value - next) + sum)
    };
    (next, next_comp)
}

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Compute EVPI for a finite row-major sample matrix.
///
/// Uses the expected-regret binary64 policy of `voiage-numerics`. Finite
/// intermediate sums or individual regrets may exceed the unscaled range;
/// only an unrepresentable final EVPI is refused. Shape dimensions must fit
/// positive `i32` values, as required by this retained R ABI.
///
/// @srrstats {G3.0} Floating-point results are compared only through explicit
/// tolerances in the shared numerical-reference tests.
///
/// # Safety
///
/// `values` must identify `rows * columns` readable doubles and `out` must
/// identify one writable double. The pointers are never retained.
#[no_mangle]
pub unsafe extern "C" fn voiage_rust_evpi(
    values: *const f64,
    rows: i32,
    columns: i32,
    out: *mut f64,
) -> i32 {
    if values.is_null() || out.is_null() || rows <= 0 || columns <= 0 {
        return INVALID_ARGUMENT;
    }
    let Some(length) = (rows as usize).checked_mul(columns as usize) else {
        return INVALID_ARGUMENT;
    };
    // SAFETY: the caller contract supplies a readable matrix of this length.
    let samples = unsafe { slice::from_raw_parts(values, length) };
    if samples.iter().any(|value| !value.is_finite()) {
        return INVALID_ARGUMENT;
    }

    let divisor = f64::from(rows);
    let columns = columns as usize;
    let mut result = f64::INFINITY;
    // ponytail: this allocation-free offline ABI recomputes row maxima for
    // each strategy, O(rows * columns^2); the main crate uses strategy vectors.
    for column in 0..columns {
        let mut maximum = 0.0_f64;
        let mut halved = false;
        for row in samples.chunks_exact(columns) {
            let row_best = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let regret = row_best - row[column];
            let scaled = if regret.is_finite() {
                if halved {
                    0.5 * regret
                } else {
                    regret
                }
            } else {
                if !halved {
                    maximum *= 0.5;
                    halved = true;
                }
                0.5 * row_best - 0.5 * row[column]
            };
            maximum = maximum.max(scaled);
        }
        if maximum == 0.0 {
            result = 0.0;
            break;
        }
        let bits = maximum.to_bits();
        let exponent = bits & 0x7ff0_0000_0000_0000;
        let scale = f64::from_bits(if exponent == 0 {
            1_u64 << (63 - bits.leading_zeros())
        } else {
            exponent
        });
        let mut sum = 0.0;
        let mut compensation = 0.0;
        for row in samples.chunks_exact(columns) {
            let row_best = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let regret = row_best - row[column];
            let scaled = if halved {
                if regret.is_finite() {
                    0.5 * regret
                } else {
                    0.5 * row_best - 0.5 * row[column]
                }
            } else {
                regret
            };
            (sum, compensation) = neumaier_step(sum, compensation, scaled / scale);
        }
        let mean = ((sum + compensation) / divisor) * scale;
        result = result.min(if halved { 2.0 * mean } else { mean });
    }
    if !result.is_finite() {
        return INVALID_ARGUMENT;
    }
    // SAFETY: the caller contract supplies one writable output double.
    unsafe { out.write(result) };
    OK
}

/// Compute raw ENBS as `EVSI - research cost`.
///
/// # Safety
///
/// `out` must identify one writable double and is never retained.
#[no_mangle]
pub unsafe extern "C" fn voiage_rust_enbs(
    evsi_result: f64,
    research_cost: f64,
    out: *mut f64,
) -> i32 {
    if out.is_null()
        || !evsi_result.is_finite()
        || !research_cost.is_finite()
        || research_cost < 0.0
    {
        return INVALID_ARGUMENT;
    }
    // SAFETY: the caller contract supplies one writable output double.
    unsafe { out.write(evsi_result - research_cost) };
    OK
}
