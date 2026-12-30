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
