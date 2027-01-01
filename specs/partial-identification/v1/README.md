# Exact bounded-outcome Manski method v1

`voiage.experimental.manski_bounds` is an experimental thin Python boundary
for `voiage_numerics::manski_bounds`. It extends Voiage's existing ownership of
generic credal and imprecise-probability calculation. It is not part of the
stable v1 Python API. Existing binary64 `credal_decisions` inputs retain their
own numerical policy.

## Typed request

Supply an Arrow table or Polars frame with exactly these ordered string
columns: `parameter_id`, `numerator`, `denominator`. Supply exactly seven rows,
in the following order:

| Parameter | Meaning | Unit |
| --- | --- | --- |
| `y_treated_obs` | Mean of observed treated outcomes | Outcome unit |
| `y_control_obs` | Mean of observed control outcomes | Outcome unit |
| `treated_share` | Population treatment share, strictly in `(0, 1)` | Dimensionless |
| `y_min` | Lower outcome-support endpoint | Outcome unit |
| `y_max` | Upper outcome-support endpoint, greater than the lower | Outcome unit |
| `p_missing_treated` | Missing outcome fraction among treated, in `[0, 1)` | Dimensionless |
| `p_missing_control` | Missing outcome fraction among controls, in `[0, 1)` | Dimensionless |

Every fraction must be reduced, use a positive denominator and use canonical
decimal integer strings without leading zeroes, a plus sign, or negative zero.
Each input integer string is limited to 1024 characters. Missing or suppressed
values are rejected; a null is never changed to zero. Observed means must lie
within the support. The method requires observed outcomes in both groups.

Keyword arguments declare a nonempty, untrimmed `outcome_unit`, exact boolean
`protected` and `public_promotion_hold` flags, optional `assume_mtr` (`null`,
`nonnegative` or `nonpositive`) and boolean `assume_mts` (default false).
Protected inputs are refused. In-memory normalized bundles and their governed
manifests must be handled explicitly by the receiving application; this small
method accepts only the declared numerical Arrow/Polars table. It does not
silently extract tables from a governed bundle.

The adapter passes a versioned request (`schema_version: 1`) to the existing
native extension. [manski.schema.json](manski.schema.json) describes its request
and response shapes. The native boundary additionally enforces canonical
fractions, row ordering, support and assumptions. No undeclared JSON fields
are accepted. Arrow IPC and Parquet can carry the table without floating
conversion; independently decoded Polars and Arrow tables must produce the
same response and digest from the same provider build.

## Exact numerical policy

All calculation uses `BigRational`. A consumer that has decimal semantics can
deliberately construct fractions with `Fraction(str(value))`. A consumer with
an exact binary64 policy can instead construct fractions with
`Fraction.from_float(value)`. These are distinct requests; the provider never
silently chooses between them or hides a discrepancy behind a tolerance.

Let `a = E[Y(1)|D=1]`, `b = E[Y(0)|D=0]`, `c = E[Y(1)|D=0]` and
`d = E[Y(0)|D=1]`, with support `[L, U]`, treated share `p`, observed means
`t, q` and missing fractions `r, s`. Then
`a` lies in `[(1-r)t+rL, (1-r)t+rU]`, and `b` has the analogous interval.
The unobserved counterfactual means `c, d` lie in `[L, U]`. The objective is
`p(a-d) + (1-p)(c-b)`.

MTS imposes `a >= c` and `d >= b`. Nonnegative MTR imposes `a >= d` and
`c >= b`; nonpositive MTR reverses those two inequalities. Their joint
feasibility is checked exactly. An empty feasible set returns
`status: incompatible_assumptions`, `tightened_bounds: null` and
`tightened_width: null`, with the unrestricted bounds retained. A singleton
zero interval remains a feasible interval. Invalid inputs are errors.

The four-mean independent vertex oracle in the native tests enumerates the
support/observed-interval levels with order restrictions, independently of
the closed-form implementation. The 432 cases include positive and negative
outcomes, both treatment shares, both missingness fractions and all six
assumption combinations. Known-answer controls also cover contradictions of
`1/10^13`, zero-width feasible sets and translation by plus or minus `10^9`.
These synthetic controls are engineering evidence, not empirical findings.

## Response, governance and receiving

Fractions return as `[numerator, denominator]` string pairs. Widths are exact
and require no binary64 representability assumption. A downstream reporting
layer may separately refuse a float conversion that would lose its reporting
contract; it must preserve this exact response as the control.

The result records the outcome unit, missingness shares, assumptions, method
identity, provider source revision/tree/dirty status/build identity and
`precision: exact_rational`. `public_promotion_hold` propagates unchanged.
`publication_authorised` and `scientific_acceptance` are always false.
`epistemic_class` remains `partial_id_bound`. This calculator cannot clear
source governance, disclosure controls, scientific limitations or research
publication requirements. The receiving application must preserve its source
manifest and every applicable hold.

`content_digest` is SHA-256 of RFC 8785 canonical JSON for the complete response
with the `content_digest` field omitted. `digest_algorithm` is
`rfc8785-sha256-v1`. Provider build fields participate in this digest.
Unknown or dirty source identities remain valid diagnostic outputs and are
insufficient for Stage A receiving. Receivers must pin and review the exact
merged upstream revision and obtain native and interoperability evidence.

Digital Equity's historical controls and existing scientific acceptance gates
remain independent. Its production implementation can be retired only after
its receiving integrator records Stage A acceptance, independent comparison
and rollback evidence for this exact upstream revision.
