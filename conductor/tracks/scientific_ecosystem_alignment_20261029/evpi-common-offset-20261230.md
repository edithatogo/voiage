# EVPI common-offset correction

## Finding and ownership

Digital Equity workstream 4 reported `EVPI-COMMON-OFFSET-1` on 30 December
2026. Workstream 3 owns this upstream numerical correction. The accepted
provider revision is `e69341fa6e38c41a9f7fa4b8ea094c699041c24d`; its
Blocker-Bounty Python method and Rust EVPI module are byte-identical to those
on main at `cbe2af5bf092d0a2e03dba7b49dcdce0bb7d3c58`.

The represented binary64 matrix `[[10^16, 10^16+2], [10^16+2, 10^16]]`
has exact EVPI 1. Subtracting two independently rounded absolute means loses
that difference. Repeating the support changes the erroneous result. The
existing Digital Equity reference and provider can disagree; neither is an
independent oracle for this newly observed range. Historical bounded receipts
remain unchanged.

## Arithmetic and estimator contract

The Rust kernel now uses the identity `EVPI = min_d E[max_j NB_j - NB_d]`.
It forms within-state regrets before reduction. Per-strategy power-of-two
normalization avoids overflowing sums and division that erases subnormal
contributions. Opposite-sign values whose individual regret overflows use a
half-scaled difference. A finite minimum remains usable when a dominated
strategy's regret mean is unrepresentable; an unrepresentable EVPI is refused.

Blocker-Bounty calls this existing Rust kernel. Its regression responses are
centered by the maximum within each state, and out-of-sample gains compare
the chosen and current actions within each state before averaging. Centering
once for the whole matrix fails when state offsets differ. Centering on a
distant dominated action can leave the competing actions with large levels.
The tests cover both counterexamples.

The polynomial features, ridge penalty, fold assignment, clipping bounds,
heuristic capture fraction and first-maximum tie rule are retained. In exact
arithmetic, subtracting a common response from every action subtracts the same
fitted response from every action because the ridge solve is linear in the
responses. Paired gains retain the same finite-sample estimator. This is a
binary64 correction, not an arbitrary-precision regression promise. Values
lost before input conversion cannot be reconstructed. Unrepresentable centered
responses, means, predictions and gain reductions are refused. Formal EVSI,
empirical scientific acceptance and publication permission remain separate.

## Evidence and receiving

The source diagnostic compares the untouched accepted Python implementation
and the candidate on the two previously declared finite laws, 12 seeds,
sample sizes 100 and 1000, five and ten folds, and original/shuffled order.
The 192 paired cases retain gate ordering; their maximum EVPPI difference is
`2.220446049250313e-16`. The existing `1e-10` absolute finite-family tolerance
is unchanged. The two exact quadrature controls and common-offset controls
require equality. The frozen source baseline records its actual Python 3.15.1
and NumPy 2.5.4 environment; it is not installed-provider qualification.

The initial candidate's focused test files contained 239 cases, including the
192 finite-family replays. They were added to the existing CI unit command and
remain covered by the installed-wheel coverage gate. Initial diagnosis executed 217 source tests
with a standalone Rust arithmetic adapter and deliberately deselected 22
public-native cases. An independent `Fraction(float(value))` expectation oracle
matched all 1,029 arithmetic/refusal controls. Those diagnostics do not satisfy
the PyO3, installed-package, typed-exchange or full acceptance gates.

The full local tox gate was refused by the unchanged 2 GiB resource reserve.
The required native/hosted checks and independent panel must qualify the exact
candidate before protected receiving. Shared changelog, task list and track
plan updates are coordinated through the receiving integrator to avoid
overlap with the concurrent Manski writer.

Digital Equity still uses its accepted provider pin and local reference.
Its reference correction, provider revision update, typed replay, acceptance
and rollback record follow upstream receiving. No downstream production code
or historical control is retired here. Reverting this upstream change and
retaining the prior downstream pin is the rollback boundary. All evidence is
synthetic and grants no research-publication authorization.

## Successor after native review — 30 December 2026

The first candidate, `9337fa1d5d7cf7e3bfb60b3bfa34d7ea95bdfb9d`, failed the
native resume equality check and two operational boundary checks. These failures
are retained in the v2 handoff. They exposed remaining copies of the old absolute
mean reduction and an intermediate-overflow refusal witness whose actual EVPI is
finite. The successor keeps that witness with its exact finite answer and adds
a genuinely unrepresentable EVPI refusal. No tolerance is widened.

The resumable entry point now calls the shared Rust kernel after validating its
progress. Its payload bytes retain the legacy divided-contribution format;
those rounded values are never used to reconstruct the final numerical answer.
New progress records identify `evpi-expected-regret-v2`. Validated v1 records can
resume, with subsequent batches saved under v2. Completed legacy records are
read without rewriting them. Historical v1 output reproduction requires the
historical provider revision. Tests retain exact input/digest checks, budget
and cancellation behavior, and checkpoint preservation on refusal.

The NumPy boundary now calls the existing native kernel, aligning the public
and typed scenario results. The calculation envelope records kernel version
`1.1.0`. Float32 inputs retain their represented values when promoted for the
binary64 reduction; missing input precision is not recovered. Other optional
accelerator backends are outside this scoped numerical acceptance.

The offline R package remains an allocation-free, dependency-free vendored Rust
implementation, rather than linking the main crate. It implements the same
expected-regret arithmetic, with positive signed 32-bit shape dimensions. An
actual offline native build and C-boundary execution match all 1,257 frozen
shared-kernel review outputs bit for bit, plus 27 exact known-answer controls
and four explicit refusals. The 16 one-ULP differences from the exact rational
oracle in the mixed-exponent review family remain recorded. Neither implementation
claims universal exact rounding. Installed R qualification remains separate.

The successor's 241 focused Python cases pass in a diagnostic source environment
with an explicitly substituted standalone Rust kernel. This exercises the
scenario, float32 and Blocker-Bounty routes but is not installed PyO3 acceptance.
The full local gate again stops before execution at the unchanged 2 GiB disk
reserve. Current-revision hosted gates and independent panel addenda remain
required before receiving.

The privacy gate identified 16 numeric outputs in the unchanged synthetic
fixture. The [versioned workstream 2 handoff](evpi-privacy-ws2-20261230-v1.json)
records exact source spans and provenance. Actual recognizer offsets are missing
from the safe hosted summary and are explicitly unverified. The Repository
Standards owner must execute the recognizer, review any exact nonidentifier
entries with neighboring positive controls, receive the shared change, and
return a qualified pin. There is no consumer exclusion or privacy-gate waiver.

## Build and provenance successor — 30 December 2026

Candidate `25314a4309191e4afb16a888de3d7750c94827d5` resolves the original
Q02 and TOBAC arithmetic failures. Its installed CPython 3.15.2 bridge passed
30 smoke tests and 22 backend tests. R package checks and installed native
smokes passed on Linux, macOS and Windows. These observations belong to that
candidate; they do not qualify a later revision or the whole workflow.

The same candidate exposed three further failures. New legacy-checkpoint tests
formatted a digest array with an unsupported hexadecimal trait. A core test
assertion did not match the Rust formatter. The R submission-readiness validator
still pinned the previous R source tree. The [v3 handoff](evpi-common-offset-20261230-v3.json)
preserves all failed logs and the independent request for changes.

This successor uses the existing byte-wise digest encoding in the checkpoint
tests and applies the required test formatting. The numerical implementation
before the core test module is byte-identical. A new R requalification record
pins the changed source tree and the observed failed workflow, including its
four successful R jobs. It retains `hosted_pending` and explicitly denies
whole-workflow qualification. All historical distribution and requalification
receipts remain unchanged.

The 24 focused provenance tests pass in the available Python 3.15.1 source
profile. They use a real isolated Git snapshot to check the candidate tree and
reject altered revision, run, job, source and qualification claims. All five
Rust files changed by this PR pass the formatter. These local checks do not
establish native compilation or installed-package acceptance.

The corrected candidate still requires native and installed checks, independent
review and the existing full-tox workflow before protected receiving. The prior
local resource-guard refusal remains recorded. The workstream 2 privacy handoff,
16 one-ULP oracle differences, accepted downstream pin and publication hold
remain unchanged. No production implementation is retired.

## Clippy successor — 30 December 2026

Candidate `c2f6aaa3f351bab16c3a57b09bdf0101f1cc8fd8` passed native Rust
coverage, including all nine resume tests, and the MSRV check. Its four installed
Python bridge jobs passed, including the CPython 3.15.2 smoke and backend tests.
Native Clippy then identified a manual integer logarithm and a resumable function
above the existing line limit. The [v4 handoff](evpi-common-offset-20261230-v4.json)
preserves the failed job and the independent request for changes.

The scale calculation now uses `u64::ilog2`. The existing zero-regret return
ensures that every subnormal operand reaching it is positive. The saved-payload
validation loop moves unchanged into a private helper called at the same point.
Expanding that call and removing the helper recreates the previous resumable
source exactly. Validation order, errors, checkpoint bytes, budgets, cancellation
and final refusal behavior retain their contract. No lint suppression is added.

A fresh standalone Rust arithmetic build reproduces all 1,257 frozen outputs
bit for bit. It retains 1,241 exact oracle matches and the same 16 one-ULP
differences. All 155 zero and subnormal scale-boundary controls match the exact
represented-input oracle. This is a bounded diagnostic, not installed-provider
qualification or a universal rounding claim.

The native Clippy, MSRV, checkpoint and installed checks must pass for the new
revision. The existing full-tox gate, independent panel, privacy dependency and
protected receiving remain required. Historical evidence and downstream code
remain unchanged.

## Refusal coverage successor — 30 December 2026

The `c2f6aaa` and `0ca5c81` Operational Assurance jobs passed all 6,595 tests
but failed changed-code coverage: 18 of 21 executable lines and three of four
branches were covered. The missing paths reject non-finite regression
predictions and overflow while summing held-out gains. The
[v5 handoff](evpi-common-offset-20261230-v5.json) preserves both failed logs
and their exact coverage-policy results.

Three new public-request controls use balanced, finite two-state payoffs with
zero strategy means and exact known-state value equal to half the action gap.
A gap of `2^1018` succeeds. A gap of `2^1022` makes the regression prediction
non-finite and is refused. A gap of `7 * 2^1018` leaves each training fit finite
but overflows the final sum of ten positive gains and is refused. The exact
average remains finite in both refusal controls: the existing regression and
gain-sum arithmetic domain is narrower than the EVPI-only kernel domain.

The committed tests run actual NumPy regression and `math.fsum` operations,
with a separate exact `Fraction` oracle. They do not mock predictions or
summation. A scoped NumPy error-state context handles expected intermediate
warnings in the prediction-overflow test while requiring the public input
error. Runtime code, coverage policy, workflows and the frozen fixture are
unchanged.

All 244 focused tests pass in the explicitly labeled Python 3.15.1 source
profile with the standalone Rust adapter. Its target-module coverage records
all 206 executable lines and all 64 branches, including the missing refusal
paths. This bounded source result does not establish installed qualification
or replace the hosted changed-coverage gate.

The parent `0ca5c81` passed native Rust formatting, Clippy, workspace tests,
MSRV and coverage, four Python wheel jobs and three installed R smokes.
Those successes retain their parent identity. The test-only successor must
pass its exact hosted checks before the final full-tox run, independent review,
privacy receiving and protected upstream merge. No downstream change or
production retirement is authorized by these synthetic controls.

## CLI compatibility successor — 30 December 2026

The frozen `80689a1` final full-tox run passed 6,598 tests, with 35 skips and
one expected failure. Its only failing environment was type checking: newly
resolved Typer 0.33.0 marks six `Option(min=1)` overloads as deprecated. The
[v6 handoff](evpi-common-offset-20261230-v6.json) preserves the exact failed
run, job, archive and log. Those successful test results do not turn the
failed full gate into acceptance.

One typed callback now checks the six ingestion resource-limit options after
Typer's existing integer conversion. Values below one raise `BadParameter`;
invalid input retains syntax exit code two and never reaches ingestion or
output writes. Defaults, accepted integer representations and the absence of
an upper clamp are preserved. This uses the existing callback API rather
than the newer `ge` argument, which is absent from the locked Typer 0.30.1.
Numerical implementations, frozen controls, dependency ranges, locks,
workflow gates and typechecking rule policy remain unchanged.

The 84 focused command-boundary tests pass with both Typer 0.30.1 and 0.33.0.
All 28 existing ingestion CLI tests also pass in the source profile. The
combined 112-test coverage run exercises all four callback lines and both
branches. Independent predecessor/candidate invocation across 144 cases per
version gives 576 total invocations and no differences in exit code, forwarded
integer limits or output-file creation. Whole-source `ty` 0.0.115 passes with
the same rule policy after reproducing all six predecessor diagnostics.

The callback API and all 84 focused cases also work with Typer 0.9.0 and its
historical Click 8.1.8 stack. This does not qualify that stack as a current
dependency graph. Combining Typer 0.9.0 with today's Click 8.5.1 produces the
same pre-existing help-construction error on both predecessor and successor.
The declared dependency range is not claimed as fully qualified, and no range
is narrowed to hide that limitation.

These are bounded CPython 3.15.2 source checks. The local dependency profile
uses read-only Digital Equity packages, including PyArrow 27.0.0, and does
not establish installed-provider acceptance. The exact successor must pass
native and installed checks, unchanged coverage gates, the final full-tox
run and independent review before protected receiving. The integrator owns
that dispatch and the existing privacy dependency. No production
implementation is retired and no publication hold is lifted.

## Styled CLI test successor — 30 December 2026

Operational Assurance on `cba43c9` passed 6,637 tests but failed 45 new
display assertions: ANSI styling split literal option names in 42 refusal
cases and three help cases. The refusal exit codes and initial error checks
passed, but later policy and no-output assertions were not reached. The
[v7 handoff](evpi-common-offset-20261230-v7.json) preserves the failed job,
its full log and independent finding `EVPI-GOV-007`.

The tests now use Click's existing `unstyle` function for display comparisons.
Raw output remains available, and exit codes, captured-policy checks and
no-output assertions remain intact. Each refusal and help case also runs
with forced styling and must contain actual ANSI bytes. The fixture enables
the real Rich renderer and restores its terminal settings after each case;
it does not mock output or disable styling globally.

All 129 focused cases and 28 existing ingestion CLI tests pass with both
Typer 0.30.1 and 0.33.0. A separate negative control omitting only the two
normalization calls fails all 45 forced-style cases while the other 84 pass.
This verifies that the regression cases detect the observed display failure.
The initial local no-colour diagnostic and formatting failures are retained.
CLI runtime, numerical source, dependency locks and workflow gates are unchanged.

The superseded full-tox run `52784251868` was cancelled by the integrator;
the API confirms completion as cancelled at `2026-12-30T15:57:09Z`. It provides
no qualification. These local source checks do not replace exact-successor
installed execution, Operational Assurance, unchanged coverage requirements,
full tox, privacy receiving or protected merge. No numerical qualification
is repeated and no production implementation is retired by this test repair.
