# Changelog

- Add experimental exact-rational bounded-outcome Manski intervals through
  the Rust core and Arrow/Polars input boundary. Preserve missingness, MTR/MTS
  incompatibility, outcome units, provider identity and publication holds.
  Existing binary64 credal semantics remain unchanged; receiving qualification
  is tracked in the scientific ecosystem alignment plan.

- Preview a maintenance patch from the public default branch with the
  repository harness. Only the owner can request a new proposal branch.
  Use public or synthetic prompts and review the resulting diff.

- Check Python files and type stubs with ty during commits. Documentation and
  workflow files no longer produce Python syntax errors.

- Keep Python at its qualified version in CI alongside uv and Rust.
  The Renovate hold now covers the release package used by setup-python.
  Both paper environments retain the regex 2026.12.23 check from #1489.
  Future updates to that pin require dependency dashboard approval.

- Run the read-only merge conflict check after CI finishes on pull requests,
  including changes outside the Arrow and R workflows.

- Bind the consolidated successor of the historical arXiv template
  architecture to its received central revision; Voiage's own receiving gates
  remain pending.
- Require a confirmed manual run on main before publishing documentation
  to GitHub Pages; retain the existing documentation builds and quality gates.

- Align the readability-tool checks with the maintained regex and Pyphen pins,
  and enforce the reviewed Pyphen license choice for the two isolated tools.

- Keep the documented Astro version aligned with the 7.5.1 site dependency.

- Preserve sequential VOI regression checks for input boundaries, sample
  counts and multi-step discounting.

- Reconcile manuscript delivery guidance with the maintained DOCX skill,
  artefact checks and the CLI-only Office restriction.

- Share subgroup validation and numeric binning between distributional equity
  and value-of-heterogeneity methods while retaining their existing behavior.

- Restore regression checks for network-analysis finite outputs, adaptive
  strategy counts, observational failure recovery and the widget factory.

- Strengthen calibration tests for alternate targets, invalid discounts and
  recovery after a modeler fails during an iteration.

- Add deterministic structural value-of-information tests for the all-model
  identity, empty selections and invalid inputs.

- Cover widget text input and missing optional dependencies without requiring
  an interactive notebook session.

- Reconcile the engineering workflow guidance with scoped ownership, current
  verification commands and release gates; refresh stale handoff references.

- Restore the repository-structure lint gate using the same pinned alint source
  and release toolchain after its original download host became unavailable.

- Admit the signed Paignia 0.1.0 backward-induction algorithm revision
  `1.0.1` in the experimental static-policy adapter. The same digest, result
  identity and declared-response checks apply to admitted revisions.

- Add optional `voiage.simulation-outcome.v1` boundary (`O01`–`O08`): `voiage-domain`
  profile/pairing/declaration/parameter contracts, `voiage-numerics` adapter
  and analytical EVPI equivalence, Arrow/Parquet interchange
  (`voiage.contracts.interchange` / `normalized_input`), and isolated
  packaged-crate verification (`scripts/check_simulation_outcome_consumer.py`
  plus CI job `simulation-outcome-consumer`).

- Reconcile capability, verification-family, and Rust-authority ownership across
  stable methods, CLI dispatch, and all 42 frontier families (`Q01`) in
  `specs/v2/capability-authority-matrix.json`, and record the `Q03`
  source-and-rights preflight inventory in
  `specs/v2/source-rights-preflight.json`.
- Consolidate Rust EVPI/ENBS numerical authority across `voiage-numerics`,
  `voiage-ffi`, and offline `#![no_std]` `r-package/voiageR/src/rust` (`Q02`),
  fixing extreme-finite overflow in `voiage_rust_evpi` and verifying parity in
  `tests/test_q02_rust_authority_parity.py` and
  `rust/crates/voiage-numerics/tests/q02_rust_authority_witnesses.rs`.
- Admit the `Q03` versioned independent reference corpus under
  `specs/v2/reference-corpus/` covering exact finite weighted EVPI/ENBS,
  discrete and nonlinear analytic EVPPI, and exact Normal-Normal,
  Beta-Binomial, and tail-certified Gamma-Poisson EVSI cases with offline
  fail-closed validation in `scripts/validate_reference_corpus.py`, while
  keeping external benchmarks (`S01`-`S06`) `candidate-source-only`.
- Add leak-free cross-fitted Rust nonlinear EVPPI estimators (quadratic with
  interactions and training-quantile piecewise-linear splines) plus
  producer-owned MARS artifact replay in `voiage-numerics` and `voiage._runtime`
  for `Q04`, with held-out R2/RMSE, realized decision gain, decision loss vs
  perfect information, and applicability warnings.
- Complete `tobac` consumer qualification Phases 1–3 (`tests/test_tobac_r11_contracts.py`,
  `tests/test_tobac_phase2_interchange_and_backends.py`, installed R11.1–R11.5
  bounded-extension provenance checks, and engineering/security controls review)
  and record installed `tobac` parity across credal LP dominance and Tobit-censored
  sequential EVSI (`CE05`).

- Add R11.1–R11.5 `tobac` consumer contract and independent exact-`Fraction`
  oracle tests (`tests/test_tobac_r11_contracts.py`) and reconcile `CE04`
  completion in Conductor tracking.
- Qualify the optional Voiage backend against tobac's frozen M2 retail case
  with both packages installed on Python 3.15.2.

- Archive the repository closeout track with the verified recovery and final
  inventory. Further native qualification remains on the HPC roadmap.

- Upgrade the documentation site to Astro 7.4.13 and Starlight 0.43.1.

- Remove two obsolete public security-report templates. The issue chooser
  links to private vulnerability reporting.

- Update `url` to 2.5.9 in both Rust lockfiles to address
  [RUSTSEC-2026-0592](https://rustsec.org/advisories/RUSTSEC-2026-0592.html).

- Move remaining HPC qualification to the roadmap and let repository closeout
  proceed with the completed Colab Spack and MLX feasibility evidence retained.

- Run the Spack Voiage import test with the installed runtime dependencies
  available through the package's normal load environment. Link the Rust
  extension through Spack's C compiler so it uses the selected GCC runtime.

- Build the Spack Polars runtime with a GNU Make version that supports
  Cargo's FIFO jobserver.

- Use Arrow's selected Spack LZ4 installation when configuring PyArrow.

- Build Arrow's checksum-pinned URI parser in the Spack package to keep
  native library resolution within the qualified installation.

- Check Voiage's installed Python and Rust imports during the Spack build.

- Build Arrow's checksum-pinned simdjson source in Spack and locate LZ4
  in its selected installation prefix.

- Record Spack as the active installed qualification and defer EasyBuild
  follow-up in the Conductor plan.

- Deploy GitHub Pages from the artifact uploaded by the completed
  documentation build. Distinct build attempts use distinct artifact names.

- Rescan the owned Linux process tree after a transient monitor error and
  retain the traceback when supervision fails.

- Share one offline Python build backend bundle per EasyBuild generation
  across the Rust, Python and Arrow support recipes.

- Install the pinned setuptools source with Python in both EasyBuild
  generations and supply the Rust build tools' offline packaging backends.

- Preserve floating-point underflow behavior in both EasyBuild Python builds.

- Verify mimalloc's installed headers, libraries and CMake package in both
  EasyBuild generations.

- Reduce setup for repository harness, version synchronization, and Frontier
  contract checks by installing only the dependencies each check uses.

- Apply the upstream Perl corpus-test fix so EasyBuild can test Perl in CI's
  temporary build directory.

- Retain fatal EasyBuild command output in the guarded build log.

- Bind Python 3.15.2 to its verified source archive for Spack builds.

- Record engineering verification, recovery-backed branch cleanup and the
  outstanding Julia registry and installed HPC acceptance gates.

- Admit a qualified Paignia static policy as a declared response for
  experimental signed-information comparisons.

- Evaluate finite signed-information payoff ledgers and welfare with the
  installed Rust extension.

- Evaluate named affine credal decision inputs from Arrow and Polars. Exact
  certificate multipliers retain their labelled support constraints.

- Evaluate censored sequential EVSI for one perspective and subgroup using
  paired posterior draws, explicit weights, and acquisition parameters by draw.

- Speed up Rust-backed EVPI with bulk float64 input transfer and avoid
  loading PyTorch on the CPU path.

- Prepare scoped paired-draw net benefits from Arrow or flat Polars columns,
  retaining draw keys, strategy order, and declared weights.
  Generic analysis preparation rejects declared weights it cannot apply.

- Archive the Apple Silicon EVPI qualification with the no-go decision
  and PyTorch MPS memory profile.

- Preserve optional JAX and scikit-learn fallback behavior while making their
  import checks explicit for static analysis.

- Require the decision agent of a signal-contingent policy to be a declared
  recipient in its signed-information design.

- Require signed-information results to substantiate verified equilibrium
  selection with a receipt that matches the chosen and evaluated policies.

- Reject unsupported solution concepts in verified signed-information receipts
  on input and in portable results.

- Evaluate censored sequential EVSI through the private Python extension.
  Observation parameters align with the declared payoff state IDs.

- Expose exact Rust credal decision certificates through the private Python
  extension, including witness fractions and incomplete-search diagnostics.

- Model action-specific Gaussian observations with left censoring. The native
  Tobit likelihood distinguishes unavailable, below-limit and measured reports
  and builds declared finite channels for sequential EVSI.

- Evaluate sequential EVSI for finite observation channels in Rust. The kernel
  supports adaptive acquisition, exact garbling and a bounded outcome search.

- Solve bounded Rust credal decision problems with exact payoff ranges,
  E-admissibility witnesses, strict mixed-dominance certificates and an explicit
  search budget.

- Add Rust contracts for bounded credal sets, direct expected net benefit at a
  fixed point, and data for E-admissibility and strict dominance witnesses.

- Gate reviewed Python release payloads and locked Cargo publication with the
  shared Critical Grype policy. Retain the full attested polyglot SBOM, a
  separately bound resolved Python/Cargo projection and its coverage receipt;
  add advisory candidate and immutable released-asset monitoring.

- Restrict automatic Julia TagBot runs to the registry bot's closed-issue
  notifications, while documenting the scoped audit exception and release limits.

- Make the observational validation example reject selection bias that its
  illustrative model does not implement, and clarify optional-dependency tests.
- Document that the testing-oriented Bayesian adaptive simulator does not yet
  incorporate updated beliefs into its net-benefit calculation.

- Publish an accessibility statement and add a template for reporting barriers.
  Direct contributors to the support guide from the GitHub issue chooser.

- Validate Innovate decision-binding versions, labels, scaling metadata, and
  finite net benefits before evaluating paired draws.

- Isolate the installed-wheel replay's package cache and honor explicit cache
  reuse in local verification.

- Use OpenSSF Scorecard 5.7.0 security fixes, surface rejected publications,
  and retain SARIF when publication fails. Remove two unused OSV exceptions.

- Update the OpenSSF Scorecard action to recognize pinned same-repository
  workflows and avoid false dependency alerts.

- Check repository structure with alint and publish a RepoHealth report in
  the GitHub Actions run summary.

- Ignore local key and credential files, publish RepoHealth reports in the
  Actions job log, and normalize final newlines and stray spaces.

- Align alint and RepoHealth with Markdown hard breaks, frozen evidence,
  and the repository's tracked lockfiles and changelog.

- Preserve dated qualification observations from older branches with their
  provenance and outstanding acceptance boundaries.

- Include financial factory and serialization checks when running the
  configuration test module directly.

- Add an Innovate decision-binding adapter that rejects duplicate or invalid
  draw identifiers before pairing strategies.

- Add the shared Python 3.15.2 privacy and secret scan alongside existing
  security checks.

- Update the shared privacy scanner pin to repair full-history audit handling.

- Audit CI runner network activity with the SHA-pinned StepSecurity action,
  while keeping Renovate as the dependency-update owner. The Julia TagBot job
  remains outside process telemetry while its pinned action uses a credential
  in a Git process argument.

- Keep the shell pre-commit check usable while preserving HPC failure receipts.

- Test Proptest 1.12 on current Rust while preserving the Rust 1.85 dependency
  lock and its compatibility, coverage, and security checks.

- Align the documentation platform guidance with the Starlight 0.42.11 pin.

- Update maintenance status while keeping dependency holds and CI timing work open.

- Clarify Voiage ownership and qualification of Value of Perspective and Value
  of Heterogeneity, with finite planning examples and POC migration boundaries.

- Document security triage for preserved paper replay locks and strengthen
  checks that only the current, patched replay can run.

- Install the source-qualified Rust compiler alongside the current CI nightly.

- Prepare Python 3.15.2 runtime and exact-source paper replay qualification,
  retaining earlier runtime profiles as historical evidence.

- Keep automated Proptest updates within the workspace's Rust 1.85 support policy.

- Keep the retained native adapter replay manifest outside routine Renovate
  maintenance while auditing its frozen lock and preserving current workspace
  updates and qualification gates.

- Reduce CI setup by running standalone checks directly, using locked tox
  bootstraps, and removing unused experimental packages from telemetry/oracles.
  Cancel superseded dependency-review and shard-qualification PR runs.

- Add a patched, exact-source manuscript replay while retaining historical locks.

- Keep release and validation scripts compatible with the current lint preview,
  and check coverage receipt identity across supported platforms.

- Align the DOCX validator's cross-platform test runner and testing-tool guidance
  with the qualified pytest and mutation-tool versions.

- Allow an externally reviewed mutation baseline to be checked on its exact PR
  before promoting the main baseline anchor.

- Align Pixi environments with Python 3.15.1 and refresh compatible dependency locks.

- Document manuscript evidence contracts and scientific acceptance, and provide
  portable final DOCX validation for research-paper deliveries.
- Keep automatic backend detection compatible with current Ruff lint rules.

- Redact detected secrets from Gitleaks audit output.

- Keep Linux wheel builders aligned with the locked Maturin version and validate
  their exact platform tags independent of tag order.

- Keep hosted prose and full verification on the same current Go patch release.

- Refresh the isolated compiler-cache preview while keeping it non-blocking.

- Update the documentation site to Astro 7.4.11 and align its platform guidance.

- Refresh the shared nightly used by Rust fuzz, Miri and ABI sanitizer checks.

- Keep frozen research environments outside Renovate's Python dependency
  discovery and update the isolated readability tools to patched NLTK 3.10.4.

- Keep Rust sanitizer, Miri and fuzz checks on their installed nightly toolchain.

- Verify the current pyOpenSci packet and record the completed pre-review survey.
  The maintainer's issue text and current disclosures are still needed.

- Update pytest and mutation tooling while preserving existing mutation outcomes.

- Keep local verification responsive on macOS by sampling only the guarded
  process group for memory use.

- Reconcile Paignia's created repository and map its decision-input handoff to the
  existing eight outcome tasks, preserving independent provider qualification.

- Link the pending simulation-outcome plan from the current roadmap.

- Add a pending cross-domain simulation-outcome adapter plan with paired draw
  identity, explicit value conventions, and no required producer-engine dependency.

- Encode Q09 evidence dependencies explicitly in the frontier planning manifest:
  `preparation_depends_on` (Q01, Q03) covers early protocol and initial software-paper
  work; `depends_on` (Q01, Q03 and Q04–Q08) governs full comparative-programme completion.
  Document the preparation/full-completion distinction in plan.md and README.md.
  No runtime code, dependencies, CI, maturity labels or external-publication authority changed.

- Record bounded delivery, security and Polars audits and an exploratory Metal EVPI assessment.

- Include canonical conformance fixtures in the Rust numerics crate archive so
  its tests run after extraction.

- Align the README and citation metadata with the published v3.1.0 release.

- Cover unfitted random forest errors and NumPy input identity.

- Remove redundant intermediate calculations from the JAX EVPI path.

- Reconcile delivery status, defer HPC qualification except MLX/Metal, and retain the installed tobac consumer receipt.

- Update the pinned PyPI publishing action to the patched release for
  GHSA-5xjx-3w67-w9x9.

- Resolve a current Node 22 patch for documentation checks and align the declared
  engine with the pinned Astro release.

- Repair hwloc and OpenMPI source download URLs for both current EasyBuild generations,
  preserving authenticated checksums and build settings. Reclaim unused hosted
  SDK capacity for Rust source checks with the existing disk reserve. Retain separate Colab
  and WSL failures without claiming installed HPC acceptance.

- Preserve declared HPC source, compiler and receipt settings by name across
  sudo boundaries, supporting sudo-rs without forwarding credentials. Initialize
  Lmod safely under strict Bash and isolate candidate checkouts per source attempt.

- Enable isolated loopback for native dependency tests while retaining external
  network denial, non-root execution and guarded descendant cleanup. Support an
  explicitly selected private user namespace and report unavailable I/O counters
  without disabling RSS, free-space or timeout protection.

- Declare checksum-bound Rust bootstrap SDK inputs for both EasyBuild
  generations and bound LLVM linking to one job in current HPC compiler recipes.

- Add opt-in full-graph HPC source fetching, resolved source receipts and
  network-denied replay before installed Spack and EasyBuild qualification.

- Refresh the unposted pyOpenSci packet with the current AI disclosure fields
  and reject unchecked review prompts being promoted to new confirmations.

- Reject a symlinked cache directory when qualifying authenticated HPC source archives.

- Use tox’s virtualenv runner and an explicit repo-local interpreter setting to
  keep every environment on qualified Python 3.15.1.

- Add opt-in authenticated Rust/LLVM source-build qualification on GitHub Actions,
  with complete upstream vendor/notice closure, offline native stages and
  descendant cleanup controls. Stable Rust 1.99.1 and the dated nightly now pass
  cold source-build, installation and installed EVPI/linkage probes with durable
  resource receipts. Full installed HPC matrix acceptance remains open.

- Add authenticated Linux Cargo/compiler-source qualification, locked offline vendor replay, reproducible Polars Git-source archives and durable source/resource receipts.

- Add bounded Linux Spack and EasyBuild 2023a/2024a dependency-graph qualification, with authenticated candidate sources and retained graph/resource receipts.

## 3.1.0

- Add labelled net benefit tensors, tie-aware acceptability, mixture frontiers,
  switch points and MCDA records in `voiage.methods.perspective_tensor`.
- Add bootstrap Monte Carlo intervals and draw-count convergence profiles for directional regret.

## Previous changes

- Add opt-in, application-owned OTLP/HTTP trace export to a loopback collector
  in the Rust diagnostics crate. The default build remains exporter-free.

- Select stable Rust 1.99.1 for the current HPC packaging candidate and pin its upstream Rust 1.98.0 bootstrap.

- Pin the Rust 1.96.0 Spack source build to its upstream Rust 1.95.0 bootstrap
  and disable prebuilt compiler downloads for that source configuration.

- Hold `sha2` at 0.11.0 in dependency automation so the Rust workspace keeps
  its 1.85 MSRV; the 0.11.1 release requires rustc 1.88.

- Renew the time-bounded OSV-Scanner exemptions for two Pydantic false
  positives so dependency scanning and the quality gates stay green.

- Preserve nested Arrow field schemas and multi-chunk column boundaries in
  normalized Parquet round trips.

- Bound optional telemetry queue capacity, attribute count and retained string
  allocations to prevent oversized records from accumulating in memory.

- Add an isolated CI qualification for fail-closed shard coverage aggregation.

- Reconcile the telemetry track's accepted pilot prerequisite while retaining
  its open need assessment and implementation gates.

- Add an experimental versioned portfolio contract for once-only shared fixed
  assets, including already-owned assets and auditable marginal costs.

- Verify that the existing portfolio contract retains scalar-cost accounting
  and rejects undeclared shared-asset fields.

- Bind operational coverage reports to their source, environment and bytes
  before enforcing coverage thresholds.

- Document the distinction between structure-only information and the existing
  structural EVPI calculation with a native numerical counterexample.

- Limit concurrent checkpoint I/O in the optional Rust preview and replay its
  freshly built checkpoint-test archive within the same job.

- Correct current native-build capacity guidance and record the completed
  GitHub Polars build while preserving byte-pinned historical replay tools.

- Verify that registered numerical assurance cases name compiled, non-ignored
  Rust tests, reject stale case references, and support archived track records.

- Exercise Cargo MSRV rejection and optional-backend controls in the Rust
  compatibility job with explicitly verified compiler and Cargo versions.

- Compute provider interoperability witnesses with the weighted decision-value
  evaluator and retain their results in operational-assurance evidence.

- Expose resumable EVPI outcomes and cooperative cancellation through the
  native Python adapter.

- Add bounded, checkpointed EVPI execution with resume identity checks and
  atomic persistence of checkpoint metadata and result payloads.

- Preserve Arrow schema metadata and content digests across normalized IPC and
  Parquet bundle round trips, including existing bundle files.

- Reduce peak memory when hashing normalized Arrow inputs while preserving
  their existing content digests.

- Include runtime contract files in installed wheels under a private package
  path so schema-driven APIs work without a source checkout.

- Add dated Rust compiler/bootstrap candidates for the native Polars build,
  authenticate the source-to-bootstrap manifest binding, and keep the core
  compiler on its stable numeric series. Native build acceptance remains open.

- Add source-bound Spack candidates for the split Polars frontend and native
  runtime, preserving exact runtime pairing and upstream feature/compiler
  defaults while keeping native build acceptance separate.

- Bind current HPC recipe candidates to the accepted source archive and reject
  missing, modified or mismatched source-qualification receipts while keeping
  native solver, build and installed-module acceptance separate.

- Qualify HPC source candidates against immutable Git payloads, runtime policy
  and embedded provenance, with bounded archive inspection and explicit
  separation from native build and installed-module acceptance.

- Add a source-derived, executable tabular translation reference with explicit
  ordering, alignment, window, missing-value, metadata and formatting boundaries.
  Verify target recipes in the clean Python 3.15.1 base environment.

- Complete the external-I/O migration acceptance on Python 3.15.1, preserving
  public APIs and workbook behavior, and record the packaging/enforcement
  handoff with exact merged-revision resource and conformance evidence.

- Generate executable Polars notebooks and enforce reviewed legacy-reference
  permissions across tracked code, templates and documentation. Separate current
  Python 3.15.1 HPC recipe declarations from immutable historical build evidence.

- Qualify caller-owned DataFrame producers against the installed base wheel on
  Python 3.15.1. Preserve index exclusion, binding values, import ownership,
  numeric buffer sharing and strict copy-policy diagnostics.

- Enforce the pandas/xarray-free base runtime with an exemption-free import lint
  and a real no-extras installed-wheel gate on Python 3.15.1, including hosted
  Linux, macOS and Windows checks. Keep pytest below 9.2 while the latest
  benchmark plugin requires the removed private node identifier.

- Remove pandas and xarray from the base runtime dependency set and align
  packaging policies with the qualified Polars/Arrow versions. Keep external
  producer test tooling separate from published wheel requirements.

- Read and write Excel workbooks through native Calamine and Polars/XlsxWriter
  engines, preserving workbook values, worksheet order and fail-soft diagnostics.
  Install `voiage[excel]` for both engines on Python 3.15.1.

- Define CSV all-null columns as Float64, retain mixed columns as text, and
  document missing-value propagation and export without changing numerical
  container validation or the public I/O API.

- Use Polars for ecosystem CSV/Parquet loading and widget CSV uploads,
  preserving CSV payloads, export formatting and fail-soft diagnostics. Excel
  retains its existing optional backend pending the dedicated migration.

- Snapshot caller-owned NumPy buffers and borrowed Polars frames so later
  input mutations cannot change constructed containers or their copies.

- Retain historical paper environments and add an exact-source Python 3.15.1
  replay profile that verifies the same scientific inputs and output hashes.

- Qualify the Python 3.15.1 runtime and Polars 2.1 dependency floor across
  development, native packaging and CI. Retain the optional PyTorch API with
  an explicit unavailable diagnostic until stable Python 3.15 wheels exist.
- Avoid per-construction query plans in container null validation while
  retaining nested-null rejection and the original performance bounds.

- Bound local verification memory, runtime and temporary-disk consumption with
  a process-group watchdog, two coverage workers and native thread limits.

- Enforce Float64 perspective-array validation, reject nested nulls and isolate
  Polars containers from caller-owned frames and labels. Retain Python 3.15.1
  qualification evidence and the pandas I/O baseline with final acceptance open.

- Replace the xarray-backed `ValueArray` and `ParameterSet` containers with wide
  Polars frames (`frame`, `from_polars`, `to_polars`; `ValueArray.values` now
  returns a NumPy array), removing xarray imports from the runtime,
  tests, examples and scripts at bit-identical numerical parity. The declared
  `xarray` and `pandas` dependencies remain until the pandas-free I/O track.

- Make Rust checkpoint persistence recover safely from stale temporary files,
  use distinct temporary names, and preserve portable directory-durability
  behavior.

- Add dry-run capability queries with structured unsupported-method errors and normalized supported-method selection.

- Bind the authoritative coverage job to the exact pull-request source head and record that provenance in CI summaries.

- Add a Rust-native execution budget with atomic batch reservations and validated checkpoint resume identities.

- Add a deterministic Rust feature/MSRV qualification matrix covering default,
  no-default, optional-feature and all-feature lanes, with an explicit locked
  Cargo verification mode.

- Use Astro 7.3.1 to repair the 7.3.0 internal logger export regression in
  documentation builds.
- Cancel superseded PR assurance runs, bound local tox parallelism and native
  numerical threads, and reuse unchanged local validation evidence to avoid
  unnecessary full-suite reruns. Required hosted checks remain unchanged.

- Prepare a fail-closed pre-closeout backlog checkpoint that binds the completed
  EasyBuild and cross-venue merges while retaining native Spack, upstream HPC,
  human, scientific, registry, identifier, and venue gates.

- Add guarded, generation-isolated native EasyBuild qualification tooling and
  a fail-closed terminal evidence contract that separately binds the pinned
  candidate and reviewed tooling checkouts, preserves build exit codes when
  module discovery fails, and isolates unload checks from the source checkout,
  without claiming a native build.

- Prepare checksum-pinned voiage 2.2.0 Spack and both requested EasyBuild toolchain candidates, cluster module instructions, and an isolated Rust source-build smoke check; upstream submission and actual HPC builds remain pending.

- Archived the completed comprehensive pre-submission hardening programme after
  exact-head hosted assurance and tree-equal merges. The hardened v2.2.0 release
  is published; pyOpenSci, rOpenSci, and JOSS submissions remain unperformed.

## Unreleased

- Qualify installed Innovate, MARS, tobac and published VOP reference cases
  against Voiage 3.1.0, including the current tobac adapter default and a
  byte-for-byte replay of the frozen VOP scenario.

- Publish the normative v3 tabular container contract (`specs/v3/stable-api.json`
  and `specs/v3/compatibility-policy.json`), revise the core API decision record
  and foundation to make Polars DataFrames the Python in-memory reference model
  at 3.0.0, and add v2-to-v3 migration guidance and governance tests.

- Pass the checked-in EasyBuild generation overlays and an optional host catalogue path to recipe validation, so dry-runs resolve the repository's provider graph instead of testing only the root easyconfig.

- Apply the overlay concretizer policy during isolated Spack recipe validation so stable and dated-nightly Rust toolchains can be resolved as separate build nodes.

- Load the full Spack overlay during HPC recipe validation so versioned provider recipes are exercised instead of falling back to incompatible catalogue defaults.

- Add an independent C consumer compatibility witness for the versioned v1
  ABI, including exact public function-pointer signatures, fixed-width layout
  assertions and checked handle lifecycle usage.

- Add an integrated 20-package VOI and software roadmap with Rust-first
  dependencies, statistical/economic/public-health extensions, dated dependency
  evidence, and parallel delivery lanes that resolve shared-contract, scientific,
  MSRV and producer-access blockers early. Planning only; no new tracks/issues.

- Make the maintainer the sole human repository decision-maker, with separated
  agent assessments and explicit historical H8 validation boundaries. Advance
  venue, scientific, security and registry evidence; correct the bounded tox
  command and remove redundant test imports without changing runtime behavior.

- Repair the bounded Ruff 0.16 dependency-preview findings across repository
  scripts while preserving runtime behavior and the current dependency and
  Python-support policy.

- Repair the Actions dependency update so Rust MSRV release lanes stay at 1.85,
  nightly sanitizer, Miri and fuzz commands use the installed toolchain, and
  uv workflow checks track 0.12.5. Preserve the historical R qualification
  receipt and mark the changed conformance workflow pending fresh hosted evidence.

- Bind the Spack Polars runtime recipe to PyPI's exact checksum-verified sdist
  URL so Spack cannot drop the `_32` suffix while deriving the source filename.
  Include the authentic current URL and historical solver logs in the Git tree.

- Reconcile both EasyBuild root graphs with their checksum-bound provider
  overlays and retain sanitized 108-module robot evidence, while keeping native
  build and installed-module qualification pending.

- Refresh the cross-venue evidence contract for the current v2.2 release,
  pyOpenSci-first execution, language bindings, and HPC package state while
  binding the final EasyBuild root merge and retaining native builds,
  submissions, and venue outcomes as explicit pending gates.

- Add a checksum-bound, offline Polars 1.42.1 EasyBuild 2023a provider with an exact dated-nightly Rust boundary and canonical Voiage consumer binding; native build, full-stack and upstream gates remain false.

- Correct the EasyBuild 2024a root graph to request the lowercase `polars`
  module name declared by the checksum-bound Polars recipe; native build and
  full-stack qualification remain pending.

- Integrate the checksum-bound Arrow and PyArrow 25.0.1 EasyBuild 2024a provider overlay into the parent provider contract while retaining native build and full-stack qualification as pending gates.

- Added a checksum-bound Arrow and PyArrow 25.0.1 provider overlay for the
  EasyBuild 2023a generation, with a pinned 2023a robot graph and native
  installation retained as an explicit follow-up.

- Add a checksum-bound Polars 1.42.1 EasyBuild 2024a provider with an exact dated-nightly Rust compiler boundary while retaining native build, full-stack and upstream gates.

- Make the estimation-variance property bound scale-aware so valid
  floating-point decompositions at large magnitudes do not fail spuriously.

- Add a source-bound stable Rust, Pydantic 2.13.4, and JSON Schema 4.26.0 EasyBuild 2024a provider layer while retaining native installation and full-stack qualification as pending gates.

- Bind the current voiageR source distribution and three-platform native smoke
  evidence to the reviewed full manual check, while preserving its two NOTEs
  and keeping CRAN and rOpenSci actions external.

- Add checksum-bound xarray 2024.11.0 and scikit-learn 1.7.2 EasyBuild
  providers for both supported toolchain generations while retaining native
  build and full-stack qualification as explicit pending gates.

- Reconcile current pyOpenSci, JOSS and arXiv guidance with the verified
  withdrawal of earlier requests and journal-first sequencing while keeping
  the survey, human-written communication and authenticated submissions
  external.

- Enforce NLTK 3.10.3 as the manuscript-tool security floor and record the
  bounded, currently unpatched model-persistence advisory without claiming the
  isolated readability environment is globally vulnerability-free.

- Inherit xsimd's builtin Spack licence metadata and validate every thin builtin
  overlay against duplicate post-install SBOM licence directives.

- Inherit builtin Spack licence metadata in the Python, Expat and OpenSSL security overlays so SBOM generation does not reject successful source installations.

- Prepare an isolated Arrow/PyArrow 25.0.1 EasyBuild 2024a provider with
  source-verified native and Python build dependencies and numerical smoke
  checks; native HPC installation remains pending.

- Select Arrow/PyArrow 25.0.1 and verified stable xsimd for HPC source builds,
  with explicit backend dependencies and preserved historical solver evidence.

- Synchronize the published HPC solver command with the Python 3.12.14
  constraint and distinguish current full-graph evidence from historical
  individual dependency receipts.

- Raise the HPC source baseline to Python 3.12.14, Expat 2.8.3 and OpenSSL
  3.6.4 while preserving catalogue builders and historical solver evidence.

- Bind the 2023a Python interpreter archive in the HPC source manifest and
  detect recipe checksums omitted from the verified source and patch inventory.

- Pin the historical agent-assurance record's narrative with an independent
  canonical digest; retain the existing schema protection against report rewrites.

- Resolve the local HPC dependency graph with checksum-bound dated Rust and
  separate stable compiler backends; native cluster builds remain pending.

- Validate agent-only sampling-harm assurance bindings and reject altered
  reports or authority claims while preserving historical evidence and pending
  independent review.

- Clarify Julia registration staging and distinguish the historical v2.1.0
  BinaryBuilder results from the unbuilt v2.2.0 candidate. Record delivered
  backlog repairs and preserved cleanup evidence without closing unmet work.

- Update the EasyBuild 2024a foundation to Python 3.12.14 throughout its build
  dependencies and refresh the OpenSSL source fallback; native builds remain pending.
- Prepare source-bound stable Rust, Pydantic and JSON Schema providers for the
  foss 2023a HPC candidate, with offline Cargo and isolated backend evidence.

- Prepare a source-verified EasyBuild 2024a dependency foundation with explicit
  provider mappings; complete native stacks and 2023a remain pending.

- Verified the complete R distribution check, including PDF and HTML manuals;
  retained its two NOTEs and the separate submission gate.

- Record the authorized backlog delivery and independently verified branch
  recovery; preserve unfinished scientific, registry and venue requirements.
- Correct sustainability eligibility and application-status claims, prepare
  an unsubmitted governance packet, and retain historical Software Heritage
  provenance without inventing RRID or Zenodo identifiers.

- Bound the paper replay command to an isolated exact-commit project and archived
  lock, while retaining the original receipt and its unverified release label.

- Preserved the recorded paper environment independently of future dependency
  locks. Dependency contracts allow compatible reviewed updates while retaining
  version bounds. Renovate inherits the owner policy with explicit library and
  interpreter safeguards; authoritative Codecov uploads use OIDC and fail closed.
- Add a local Spack overlay with verified source hashes for missing HPC
  dependency recipes, required Arrow features, isolated solver evidence and
  explicit native build limits.

- Prepare a source-pinned v2.2.0 Julia binary recipe alongside the retained
  v2.1.0 build evidence. New BinaryBuilder execution and registry acceptance
  remain pending; no generated JLL identifier is assumed.

- Add optional measured test-feedback profiles with dependency-aware selection
  and bounded mutation and coverage experiments. Preserve the full clean CI
  suite and its existing coverage and release gates.

- Bound confirmed maintainer declarations and journal-first sequencing to the
  recorded decision. Retained separate survey and human-authorship action gates
  and verified withdrawal receipts for the earlier pyOpenSci requests.

- Reconciled Conductor status with the published v2.2.0 release and merged
  venue-packet repairs. Retained historical evidence and made the remaining
  maintainer declarations, contact-capacity and external venue gates explicit.
- Updated the lifecycle regression contract to distinguish the active v2.2
  queue from historical v1 release and registry records.
- Aligned both manuscript sources and unposted venue packets with published
  v2.2.0, the separate R Rust kernel and scalar R/Julia interfaces. Historical
  archives and human attestations remain explicitly historical. Added current
  pyOpenSci disclosure gates and preserved the already selected JOSS route.
- Reject semantic-HTML previews that omit manuscript figures, even if the
  conversion process exits successfully.
- Correct JOSS preflight status handling while rejecting missing required
  gates and enforcing partner eligibility and current human declarations.
- Limit a secret-scanner exception to the exact public Authentext provenance
  line and audit file; retain scanning of other values and paths. Correct a
  preprint sentence-spacing warning without weakening LaTeX linting.
- Bind research replay to reviewed public wheel hashes and installed payload
  bytes. Retain its exact CSV in the repository for fresh-clone verification.
- Replayed the historical VOP research workflow against published voiage 2.2.0
  in separate supported environments, with hash-checked data exchange and
  numerical-reference tests. Preserve the distinction from new human use or
  independent adoption.
- Reconciled citation metadata, roadmap and unposted submission projections
  with the verified public v2.2.0 release; reject mismatched publication
  identities, missing receipts and inconsistent registry artifact evidence.
- Published the reviewed v2.2.0 payload to TestPyPI, PyPI, and an immutable
  GitHub release after exact-hash checks, provenance verification, and clean
  Python 3.12, 3.13, and 3.14 installations. Venue submissions remain pending.
- Recorded the verified v2.2.0 source-candidate merge and its validation
  checkpoint, using the retained squash merge for future phase comparisons.
  The signed release is public; venue submissions remain pending.
- Include the already merged pnpm 10.34.4 security update in the final release
  candidate and revalidate its documentation tooling before tagging.

## [2.2.0] - 2026-08-30

- Bound installed-provider test subprocesses and allow explicit dependency-cache
  reuse while preserving fresh consumer environments and real wheel installs.
- Derive new decision-card producer versions from installed package metadata;
  preserve unknown historical producer versions instead of assigning a release.
- Completed the repository-owned pre-submission hardening programme through
  the standalone R package, current pyOpenSci/rOpenSci/JOSS evidence, exact
  source/release reconciliation, governance and maintenance policy, Scalene-
  guided test repairs, deterministic parallel testing, cache and duplicate-
  build improvements, and isolated dependency/runtime preview observations.
  The published v2.1.0 release remains historical; no later release or venue
  submission was performed before the v2.2.0 release candidate was prepared.

- Made `voiageR` a self-contained compiled source package: its EVPI and ENBS
  paths now link a dependency-free, offline Rust 1.85 kernel into registered R
  native routines, require no ambient VOIAGE shared library, and run from a
  clean 2.1.0 source archive. Removed the tracked obsolete 0.1.0 tarball.

- Mapped all pinned rOpenSci general and Probability Distributions standards
  with item-level `srr` evidence or justified non-applicability, documented why
  the optional Python EVSI bridge does not make the R package a Bayesian-model
  implementation, and passed the pinned `srr_stats_pre_submit()` completeness
  and compliance thresholds with no TODO standards.

- Consolidated all 21 previously active Conductor tracks into the canonical
  pre-submission comprehensive-hardening programme (#1033), preserving
  unfinished work as migrated rather than completed and repairing live code,
  schema, test, documentation, and submission-staging references after archival.

- Pinned the current pyOpenSci, rOpenSci, JOSS, PyPA, SLSA, OpenSSF, and
  FAIR4RS criteria to dated primary-source revisions for the no-submission
  hardening programme, including current human-review, AI-disclosure,
  statistical-standards, research-impact, packaging, and provenance boundaries.

- Refreshed the pre-submission software and analytical-method landscape,
  correcting current package metadata, adding two direct research
  implementations and two hosted comparison surfaces, and recording recent
  risk-model and missing-data EVSI work as candidates rather than supported
  capability claims.

- Audited integration, data, domain-template, example, and executable-workflow
  coverage, preserving eight evidence-backed gaps for disposition before
  submission rather than treating schema presence or synthetic fixtures as
  proof of external interoperability.

- Audited repository structure, execution ownership, stable Python API, C ABI,
  installed artifacts, and R/Julia binding truth, identifying a critical
  self-referential parity claim and six additional installability,
  compatibility, capability-matrix, and artifact-hygiene gaps.

- Repaired the core and binding contract by replacing false cross-language
  `DecisionProblem` claims with resolvable dispositions, adding an immutable
  v2.1.0 ABI baseline and compatibility checker, publishing the current
  method-level capability matrix, and removing eager method imports from the
  top-level package path.

- Hardened integration and data evidence with content-verified fixture-only
  dataset records, explicit decision-tree XML and R-inspired JSON profiles,
  optional `.xlsx` support through `voiage[excel]`, validation levels for domain
  templates, an offline example-smoke manifest, and a four-domain executable
  source-to-report workflow corpus.

- Narrowed enterprise adapter, TreeAge, BCEA, and hesim language to the
  repository-defined interchange profiles actually tested, documented RDS and
  legacy `.xls` as unsupported, and retained four analytical candidates as
  research previews or reviewed exclusions rather than stable capabilities.

- Refreshed the 214-package uv lock, audited the stable and preview dependency
  frontier, and recorded eight dependency-policy findings. Runtime vulnerability
  and Cargo policy scans are clean at blocking severity; preview upgrades remain
  isolated pending compatibility, numerical, Arrow, CPU-fallback, and timing
  evidence.

- Prepared a current, locally validated, unposted pyOpenSci review packet for
  `v2.1.0`, pinned to the inspected upstream template and public release
  evidence. The candidate still requires maintainer confirmation, every human
  attestation remains unchecked, and no survey, contact, submission, review,
  acceptance, DOI, badge, JOSS referral, merge, or release is claimed.

- Archived the completed pyOpenSci-first/JOSS-fast-track repository-readiness
  track after PR #1029 merged with green hosted assurance, and repaired its
  schema-1.0 evidence chain while preserving issue #471 and every external
  inquiry, referral, submission, review, acceptance, publication, DOI, and
  badge outcome as pending or unperformed.

- Added Metamorphic Testing (MT) and Deterministic Simulation Testing (DST) suites (#657) in `tests/test_metamorphic_voi.py` and `tests/test_deterministic_simulation.py` verifying 8 metamorphic relations, bit-exact RNG reproducibility, chunk partition invariance, and fault injection recovery.

- Added automated Gitleaks secret scanning (`.gitleaks.toml` allowlist, `.github/workflows/gitleaks.yml` workflow, and `.pre-commit-config.yaml` hook) for continuous credential leakage prevention.

- Expanded continuous fuzz testing across Rust libFuzzer kernels (`stable_enbs`, `sample_matrix`, `stable_evpi`) and Python Hypothesis fuzz testing in `tests/test_fuzzing_python.py`.

- Added structured GitHub Issue Forms (`bug_report.yml`, `feature_request.yml`, `method_proposal.yml`), issue config routing (`config.yml`), and root pull request template (`.github/pull_request_template.md`).

- Added `CONTRIBUTORS.md` CRediT taxonomy statement and `AI_CONTRIBUTIONS.md` transparency disclosure ledger (#323).

- Added comprehensive Decision Correctness and Industry-Scale Assurance Suite (#584), formally verifying counterfactual consistency, non-negative regret bounds, EVPPI upper boundedness, budget constraints, calibration shift detection, and chunked streaming invariants.

- Added local-first offline Decision Studio and Business Reporting (#581) in `voiage.decision_studio` with scenario analysis, Expected Opportunity Loss (EOL), Multi-Criteria Decision Analysis (MCDA), self-contained offline HTML dashboards, and executive Markdown reporting.

- Surface industry decision contracts across language bindings (#579) via `specs/abi/industry-decision-binding-dispositions.json` and `voiage.binding_dispositions`.

- Added Decision-Focused Model Value (#576) and Policy/Uplift VOI (#578) in `voiage.ml_policy_voi` comparing models by downstream decision loss and valuing heterogeneous CATE interventions under constraints.

- Added Enterprise Model, Lineage, Metric, and Experiment Adapters (#583) in `voiage.enterprise_adapters` supporting MLflow, OpenLineage, dbt Semantic Layer, GrowthBook/Statsig, EconML CATE, and probabilistic forecasts.

- Added Decision Cards, Decision Registry, and signed result bundles with SHA-256 cryptographic verification (#580) in `voiage.decision_card`.

- Added curated Domain Templates and Adapter Registry (#577) with 9 enterprise decision templates across marketing, pricing, sales, finance, credit, operations, and inventory.

- Added Customer Churn & Retention worked example and dataset registry pack snapshots (#574, #575).

- Reconciled industry Decision Problem and Intervention contracts (#566) in `voiage.schema`.

- Bind the exact green v2.1.0 conda-forge and Yggdrasil candidate heads to an
  immutable Conductor receipt while preserving external merge, generated
  registry, indexing, and publication gates.

- Record the verified v2.1.0 GitHub and PyPI publication receipts while keeping
  external registry and manuscript acceptance as separate gates.

- Prepare the non-regressing 2.1.0 release line for the stable core while
  retaining M22–M31 and other frontier APIs at experimental maturity.

- Upgrade the documentation toolchain's transitive `fast-uri`, `js-yaml`,
  `nanoid`, and `postcss` dependencies to patched releases.

- Consolidate the remaining configuration and metamodel test candidates,
  including exact config serialization, configurable parallel factories,
  sparse prediction conversion, and diagnostic/protocol fallbacks.

- Record exact-head hosted Rust/Python/R/Julia installed-parity evidence while
  retaining M22–M31 at experimental maturity and Mojo as unsupported.

- Added an experimental exact finite static/dynamic heterogeneity-value
  decomposition for #599, including the four-value identity, an optional EVSI
  extension, strict schemas, CLI/API execution and honest selection/parity
  boundaries.

- Record the owner-approved experimental-only scientific disposition for C18
  M22–M31, preserve stable-promotion and external-acceptance boundaries, and
  harden hosted Julia/R binding assurance with isolated and installed-package
  test lanes.

- Expose signed, Rust-authoritative ENBS through the additive C ABI v1.1 and
  the retained Julia binding, with capability discovery, no-write failure
  behavior, native smoke coverage, and explicit external registry gates.

- Record the merged registry-readiness delivery PR in every Conductor
  projection, refresh its live external-gate audit, and reject cross-reference
  manifest paths outside the repository's track and archive roots.

- Archive the repository-complete research-software registry readiness track,
  reconcile the recorded JOSS AI affirmation and developer research use, and
  keep RRID, arXiv, JOSS, community-engagement, and external registry outcomes
  as explicit fail-closed gates.

- Prepare the sampling-acquisition-harm H8-D-B remediation and independent-
  review intake: retain all 19 findings as pending, cover all four adjacent
  methods with negative non-alias tests, preserve the historical H8-C snapshot,
  and add fail-closed source and eligible-human commissioning contracts without
  claiming scientific, source, runtime, study, publication or release authority.

- Strengthen experimental COSS and EVSI/EVPI efficiency assurance with an
  explicit no-study commissioning decision, replayable joint selection
  uncertainty, paired ratio uncertainty, portable request/result schemas and
  packaged fixtures/capabilities that execute from an installed wheel.

- Bind experimental estimation-focused variance results to their declared
  target, conditioning or sampling model, estimator design and solver request;
  expose separate specification, runtime-input, binding and full-request
  replay digests for exact, outer, nested and coupled estimator designs.

- Align experimental COSS selection-probability normalization with its declared
  absolute and relative tolerances, and expose complete tied-optimum sets plus
  selection-uncertainty availability through accessible plot encodings.

- Correct estimation-focused EVSI variance aggregation to use declared prior-
  predictive probabilities, bind replay assurance to the actual runtime input,
  and enforce the scalar result contract across Rust, Python, CLI and schemas.

- Add an experimental exact finite outcome-conditional sample-information
  evaluator with `delta-EV_x`, `VSI_x`, EVSI, predictive-probability-weighted
  population `sigma-VSI`, `rVSI_delta`, weighted quantiles/tails, strict
  schemas, deterministic API/CLI execution and independently reconstructable
  result assurance. Expectation-only tower identities and complete-tie policy
  diagnostics prevent `rVSI0` from being conflated with policy-switch mass.

- Add experimental exact finite signed and social information value for issue
  #598/C18-M29. The strict Python/API/CLI contract retains negative private and
  social values, selective-sharing comparators, transfer/cost ledgers, complete
  ties, rights receipts, harm/avoidance/switch/winner-loser diagnostics and
  scoped Blackwell checks. Persuasion, mechanism design, rational inattention,
  general game solving, stable promotion and polyglot parity remain gated.
- Added an experimental exact finite belief-state sequential information
  contract with intervention-aware learning, matched Bellman comparators,
  gross/net and myopic/nonmyopic values, conditional sensing diagnostics,
  complete policy trees, strict schemas, CLI execution and deterministic
  assurance. Independent remediation now makes nested input/result validation
  fail closed, bounds adaptive, no-information, myopic, conditional-sensing and
  fully observed regret recursion before evaluation, memoizes repeated beliefs,
  and restricts dual-control diagnostics to state-informative, action-dependent
  learning with a usable downstream response. Stable and polyglot claims remain
  gated.

- Add an experimental exact finite event-localized information evaluator with
  perfect and imperfect binary-event VOI, policy-relative information density,
  signed centered diagnostics, strict fixtures, CLI/API and result-only plots.
  Bind its portable result to auditable partition evidence and independently
  reconstructed event, channel and density marginals.

- Added an experimental exact finite risk-sensitive and constrained
  perfect-information contract for issue #570, with expected-value/utility,
  lower-tail CVaR, minimax-regret, deterministic/chance constraints, CLI,
  fixtures, and explicit non-Python/stable-promotion gates.

- Add experimental exact finite forecast-signal decision value with declared
  horizon, freshness, latency, lead time, feasible actions and costs; separate
  oracle and deployed value, calibration loss, regret avoided and maximum
  price; and expose strict Python, CLI, schema and fixture surfaces. Forecast
  training, stable promotion and polyglot parity remain gated.

- Add an experimental exact finite implementation-information decomposition
  for EVPIM, EVSIM, realizable EVPI, EVP, IA-EVSI and their interaction. The
  strict v1 contract exposes state/action cell values, realised-action uptake,
  uptake changes, complete ties, costs, population/time scaling and identity
  residuals without assuming implementation is independent of information.
  The legacy `value_of_implementation` multiplier remains available as a
  separate compatibility surface; scientific review, polyglot parity, stable
  promotion and release remain gated.

- Add experimental exact finite uncertainty-modelling value with declared
  point-estimate, two-/multistage nonanticipative policies, EEV, recourse,
  wait-and-see, direction-aware VSS/EVIU and EVPI, infeasible-recourse status,
  strict schemas, fixtures, Python API and CLI. DVSS/VMS, scientific review,
  stable promotion and polyglot parity remain gated.

- Add experimental exact finite information-source portfolio VOI from a
  declared joint-world law, including governed procurement constraints,
  complete ties, gross/net value, willingness to pay, conditional marginals,
  decision-value Shapley attribution, schemas, fixtures, CLI and documentation.
  Scientific review, stable promotion and polyglot parity remain gated.

- Add experimental exact finite additive MCDA perfect-information value with
  fixed ex-ante normalization, correlated criterion/preference states,
  criterion/preference/joint decomposition, complete ties, regret,
  rank-acceptability and Pareto diagnostics, an installed Python API and CLI,
  and two accessible plots. Scientific review, stable promotion, release, and
  Rust/R/Julia parity remain gated.

- Add experimental exact Value of Distribution-Family Information with strict
  schemas, a discrete-index EVPPI evaluator, complete ties, signed net VDI,
  provenance, CLI, documentation and explicit unsupported language surfaces.

- Expand standardized-ingestion benchmark evidence to bounded local Croissant
  CSV and Frictionless CSV, JSON Table, Parquet, and Arrow IPC profiles;
  record conversion stages and workload dimensions without adding flaky
  wall-clock budgets or remote-parser performance claims.

- Add DataFrame-interchange consumer edge-case contracts for non-contiguous
  pandas slices, typed zero-row inputs, and no-column producers while
  preserving the single Arrow-backed preparation path and diagnostics.

- Add an executable standardized-ingestion support matrix tied to current
  provider capabilities, supported Python versions, dependency-neutral extras,
  and local source-policy/workflow evidence boundaries.

- Add experimental deterministic sensitivity and scenario analysis with an
  exact installed-wheel request contract, complete ties and switch brackets,
  normalized-record CLI, accessible evaluated-grid tornado plot, and explicit
  unsupported polyglot dispositions.
- Harden built-in Croissant and Frictionless source preflight so unsupported
  URI-style, DNS-like, archive, redirect-shaped, and transform declarations
  fail before resolver/materializer callbacks, cache creation, or receipt
  construction.
- Add a provider-neutral explicit source-selection request to the ingestion
  registry, with Croissant record-set/distribution CLI options and a
  single-materialization normalize summary path.
- Extend the canonical decision conformance matrix with deterministic strict
  local Frictionless JSON Table, Parquet, and Arrow IPC file resources. Their
  prepared inputs, EVPI, schema fingerprints, and materialization receipts are
  checked against direct normalized input; malformed JSON/Parquet resources and
  Arrow streams remain rejected.
- Add a declared long net-benefit fixture with Croissant, Frictionless, and
  direct Arrow normalization and EVPI equivalence evidence; preserve explicit
  sample, strategy, and value bindings rather than inferring long-table roles.
- Add a deterministic cross-domain method-applicability matrix and CEAF
  equivalence evidence for the engineering cost/outcome reference fixture;
  explicitly bound the ML and business fixtures to the methods and data shapes
  they actually provide.
- Extend metadata-only `voiage ingest inspect` with descriptor-declared table,
  field, and key summaries plus stable unsupported-feature diagnostics. This
  projection never resolves a declared resource or selects a source pair.
- Add a strict local Frictionless Parquet profile: descriptors must declare
  `format: parquet`, use a `.parquet` path, declare primitive fields, and omit
  dialect settings. Parquet input is streamed through bounded Arrow batches
  and carries the same verified receipt and source-policy limits as CSV/TSV.
- Add explicit, receipt-identified local Croissant record-set/distribution
  selection for descriptors with multiple pairs. The profile rejects missing or
  mismatched selectors and unsupported `FileObject` or `FileSet` distributions
  without inferring a source relationship.
- Add a strict local Frictionless JSON Table profile for explicit `.json`
  resources containing UTF-8 arrays of object rows, with Arrow receipts and
  fail-closed rejection of parser declarations and envelope shapes.
- Add Croissant `contentSize` byte-integrity validation and a file-backed
  supported/rejected profile map; unsupported integrity forms now fail before
  resource materialization.
- Add fail-closed parsed-row limits for built-in Croissant and Frictionless
  delimited resources, including a `voiage ingest --max-resource-rows` policy
  option on materializing commands.

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added experimental Rust-owned COSS and EVSI/EVPI efficiency contracts with
  strict Python orchestration, signed-ENBS optimization, uncertainty and
  bounds diagnostics, accessible CLI/plot/report surfaces, and an exact
  constrained portfolio result that preserves advanced design declarations
  and separate gross/net EVSI and ENBS. Portfolio model effects and disjoint
  incremental costs now require provenance assurances, and optimizer ties are
  anchored to the fixed global maximum.
- Added a disposable external provider-wheel contract that installs an
  entry-point consumer in a fresh environment, preserves base-import isolation,
  and exercises explicit allow-listed discovery against the public ingestion SDK.
- Hardened the strict Frictionless profile so unsupported field constraints and
  declared `missingValues` fail before a resource is read; structured citation,
  usage, and namespaced governance metadata now survive normalization.
- Bound the frozen ingestion-provider SDK v1 to a machine-readable consumer
  fixture, rejected empty provider identities at registry registration, and
  added clean optional-parser import-isolation coverage while the intentionally
  dependency-neutral ingestion extras remain unpromoted.
- Added enforceable standardized-ingestion CLI provider assertions and explicit
  binding-profile selection, with stable exit codes for safe source, binding,
  and output failures. Resource projection remains unavailable where built-in
  provider capabilities cannot enforce it.
- Added the experimental Rust-authoritative expected-utility information-
  pricing family with Python facade and CLI for EUI, CEI, BPI, SPI and anchored
  PPI; VoC is a presentation of the same clairvoyant result, monetary EVPI is
  restricted to verified affine reductions, and machine-readable capability
  records preserve unsupported R/Julia and external Mojo boundaries.
- Added pandas and Polars DataFrame-interchange consumer coverage for nullable
  categorical and timezone-aware columns, index exclusion, and conservative
  copy diagnostics based on the Arrow conversion actually returned.
- Hardened local standardized-ingestion source policy against scheme-only URI
  forms and archive references before any resource access; archive extraction,
  DNS, redirects, and remote retrieval remain unsupported and fail closed.
- Added a combined Croissant context-array and governance fixture that proves
  descriptor-only inspection and materialization-receipt preservation; the
  conservative local profile now rejects unexpanded JSON-LD context objects.
- Expanded the file-backed Frictionless CSV corpus with declared receipt and
  offline-replay evidence, metadata-only inspection coverage, and fail-closed
  duplicate-field and unsupported-dialect descriptor fixtures.
- Accepted the standard JSON-LD context-array form for the supported Croissant
  1.1 offline profile and added an adversarial fixture that rejects the
  distinct Croissant 1.10 context.
- Reject hard-linked standardized-ingestion cache entries so a verified object
  cannot share a writable inode with an untrusted alternate path.
- Added experimental scalar estimation-focused `EVPPI_var` and `EVSI_var`
  methods backed by Rust, with versioned contracts, PyO3/Python façades,
  deterministic bootstrap assurance, CLI/report/plot surfaces, independent
  references, and explicit polyglot capability dispositions. Vector
  scalarization and stable promotion remain scientific-review gated.
- Added executable CLI walkthrough evidence for the canonical Croissant ML and
  Frictionless engineering reference descriptors.
- Linked the README to the standardized Croissant and Frictionless ingestion
  workflow, supported-profile matrix, offline policy, and cross-domain examples.
- Added a deterministic validator and explicit regeneration path for the
  standardized-ingestion fixture digest manifests, covering both canonical
  Croissant/Frictionless source corpora.
- Pinned each standardized-ingestion fixture corpus to a format-neutral
  normalized schema and content identity, and added conformance checks for
  declaration-order rejection and receipt-digest sensitivity.
- Expanded the offline Croissant 1.1 fixture corpus with fail-closed coverage
  for integrity declarations, non-CSV media types, and field sources.
- Reject malformed Croissant distribution and record-set entries through the
  stable ingestion error boundary rather than leaking implementation exceptions.
- Add a file-backed Frictionless malformed-resource fixture to the fail-closed
  ingestion conformance corpus.
- Reject non-object Croissant and Frictionless descriptor roots through the
  stable ingestion error boundary before provider-specific parsing.
- Make the public Croissant and Frictionless provider exports lazy, keeping
  ordinary `voiage.ingestion` imports free of source-format adapter imports.
- Export future GitHub release attestations as discoverable SLSA
  `.intoto.jsonl` assets and add time-bounded OSV exceptions for two Pydantic
  advisories that do not affect the required and locked Pydantic 2.13.4.
- Update the pinned OpenSSF Scorecard action to v2.4.4 so its v5.5 scanner
  applies the repository's documented OSV exceptions.
- Expanded DataFrame-interchange SDK consumer contracts for copy-policy
  forwarding, nullable and timezone-aware schemas, explicit binding validation,
  and canonical preparation; business standardized-ingestion reference cases
  now exercise that public SDK with an explicit zero-copy policy.
- Added validated multi-resource Frictionless CSV ingestion with preserved
  intra-package foreign-key references.
- Added Phase 7 standardized-ingestion assurance coverage for rejected remote
  URI schemes and secret-safe errors, plus comparable Croissant and
  Frictionless parse-to-Arrow, normalization, EVPI, and peak-memory benchmarks.
- Froze the v1 ingestion-provider SDK with capability-identity validation and
  a published compatibility/publication contract; expanded DataFrame consumer
  validation for categorical nullable columns and index exclusion.
- Published executable ML, engineering/operations, and business reference-case
  evidence across Croissant, Frictionless, and direct DataFrame inputs, with
  normalized-schema, pinned-resource, provenance-digest, and EVPI equivalence.
- Preserved scalar Croissant field `dataType` declarations as descriptive
  normalized metadata, while rejecting structured declarations that could
  introduce unsupported semantics.
- Wired built-in Croissant and Frictionless providers through verified,
  content-addressed materialization so declared SHA-256 resources can replay
  offline; Frictionless now verifies supported `hash` and `bytes` declarations.
- Added property-based cross-format conformance coverage proving that explicit
  VOI bindings preserve normalized strategy order and EVPI when DataFrame and
  direct producers emit decision columns in either order.
- Added explicit offline, verified-cache, and resource-size policy flags to
  every standardized-ingestion CLI command while retaining local-only access.
- Added an idempotent historical Conductor normalizer, a complete 223-finding
  baseline audit, and regression contracts for current metadata, registry,
  archive, and external-gate boundaries.
- Added a validated SciCrunch registration answer-and-evidence packet with
  explicit account-declaration, submission, curation, and RRID-assignment
  boundaries.
- Switched dependency-update policy from Dependabot version updates to the
  Renovate configuration, covering Python/uv, Cargo, npm, and GitHub Actions.
- Added a second standardized-ingestion reference case that derives EVPI from
  explicit cost and outcome bindings across Croissant, Frictionless, and direct
  Arrow inputs.
- Documented the conservative Croissant, Frictionless, and DataFrame
  interoperability profiles and their explicit unsupported boundaries.
- Added `voiage ingest validate` for safe, machine-readable validation of a
  supported dataset descriptor and its declared local resources.
- Expanded `voiage ingest inspect` with stable provider capabilities, safe
  provenance, preserved governance metadata, and ingestion diagnostics.
- Added fail-closed configurable local-resource size limits to standardized
  ingestion source policies.
- Added policy-scoped, content-addressed local materialization caches with
  SHA-256 verification and explicit offline replay for standardized-dataset
  resources.
- Recorded a fail-closed assessment of Hugging Face and OpenML registry
  integrations; no registry-specific provider is enabled without pinned,
  receipt-bound remote-materialization evidence.
- Extended the generic DataFrame-interchange adapter with explicit no-copy
  enforcement and pandas category, nullable-value, and timezone conformance
  coverage.

### Changed

- Added a bounded retry around the TestPyPI Simple API download so propagation
  lag after the JSON API exposes a reviewed release does not create a false
  negative in the supported-Python smoke matrix.
- Prepared the `v2.0.1-rc.4` TestPyPI candidate with explicit ecosystem version
  projections, a deterministic aggregate root for dependency-only Python SBOM
  input, and a source-bound UUIDv5 CycloneDX serial number required by GitHub
  SBOM attestations. RC1 and RC2 failed closed before registry publication.
  RC3 was published to TestPyPI with exact reviewed bytes and attestations, but
  its hosted smoke stopped at the verifier's direct staging-host constraint;
  RC4 verifies the same PEP 740 contract through TestPyPI's Integrity API.
  Promotion remains fail-closed for provenance retrieval, cryptographic
  verification, exact reviewed hashes, and supported-Python installation.
- Frictionless CSV ingestion now rejects duplicate descriptor field names and
  duplicate CSV headers through the stable ingestion error boundary.
- Hardened stable and prerelease publishing across Python, Rust, R, and Julia:
  TestPyPI now verifies the complete reviewed distribution set and every
  attestation; prereleases cannot reach production PyPI or become the latest
  GitHub release; Rust publication is bound to a signed tag and shared manifest;
  and retained bindings validate exact shared source and version identity.
- Expanded Renovate to cover declared R and Julia compatibility minima, added
  merge-queue coverage to polyglot assurance, and repaired push-time dependency
  inventory generation so its CycloneDX input always has a root component.
- Recorded the authenticated SciCrunch submission, no-match duplicate check,
  account declarations, confirmation page, and pending external RRID curation.
- Expanded the compiled conda-forge recipe from a Python 3.12-only build to
  the supported Python 3.12+ build matrix and added installed-package checks
  for native Rust-core loading, version agreement, and a known EVPI result.
  The revised staged-recipes submission passes lint and Linux, macOS, and
  Windows builds for conda-forge's current Python 3.12 and 3.13 variants.
- Reconciled registry-readiness records with the green conda-forge
  cross-platform build, the reviewed release-bound JOSS PDF, and the
  authenticated incomplete replacement arXiv submission.
- Bound the JOSS manuscript and registry-readiness records to the public
  v2.0.0 release, its clean-install evidence, mixed-language CycloneDX SBOM,
  provenance, package digests, crates.io publications, and Software Heritage
  snapshot.
- Updated the conda-forge recipe for v2.0.0 and the confirmed maintainer
  identity, and moved artifact workflows to immutable Node 24-native action
  revisions.

### Fixed

- Made `voiage ingest inspect` genuinely metadata-only. It now uses registry
  inspection without resolving declared resources or VOI bindings; materialized
  provenance, governance, receipt, and data-quality output remains available
  from validation, normalization, and calculation.
- Corrected the compiled conda recipe's runtime Python requirement so it
  satisfies conda-forge's non-noarch packaging contract.

## [2.0.0] - 2026-07-26

### Added

- Added a machine-readable JOSS article contract with an exact 1,600 ±2% body
  target, structural YAML validation, ordered substantive section budgets, a
  comprehensive claim ledger, queued SourceRight reference sidecars, and
  source-hash-bound editorial assurance.
- Added pinned SourceRight citation reconciliation, selected Authentext
  pattern checks, review-only Textstat evidence, adversarial contract tests,
  and retained assurance artefacts to the hosted Open Journals workflow.
- Added a six-role round-six JOSS review and a separate three-way
  source-verification pass, with manuscript scores kept distinct from release,
  engagement, human-attestation, and editorial gates.
- Added independent analytical checks for the worked example's EVPI, EVPPI,
  and EVSI values, plus a permanent eight-role round-four JOSS review record.
- Added complete worked-example equations and benchmarks, a structured
  reproduction manifest, clean non-destructive regeneration checks, accessible
  tabular figure data, and separate round-five JOSS editorial reports with a
  prioritised synthesis.
- Packaged the shared EVPI reference fixture with the Julia binding and added a
  standalone-package test that cannot depend on the monorepo layout.

### Changed

- Reconciled the JOSS readiness contract with the current distinction between
  demonstrated research use as a pre-review gate and non-author engagement as
  a detailed-review criterion and strong positive pre-review signal; retained
  independent validation as an author-selected prerequisite.
- Refined the JOSS worked example after independent screening, methodological,
  and plain-language reviews: distinguished generating and simulated means,
  defined the future-person denominator, bounded the algebraic study model,
  clarified discounting and timing assumptions, narrowed EVPPI interpretation,
  and added implementation-independent correctness evidence.
- Bound the criteria-reconciled JOSS source to its successful hosted Open
  Journals build, artifact and PDF digests, exact 1,629-word contract result,
  current Textstat evidence, and complete six-page visual review.
- Refined the JOSS manuscript for non-specialist readers, clarified the EVPI
  and study-uptake interpretations, expanded the required AI-assistance scope,
  and linked all affiliations to verified ROR identifiers with fail-closed
  metadata tests.
- Rewrote the JOSS opening and architecture account in plain language,
  strengthened the separate-package rationale, identified regression-estimated
  EVPPI and conditional scenario results, corrected cross-language test
  evidence, and labelled and cross-referenced the worked-example figure.
- Reclassified arXiv announcement as the author's sequencing preference rather
  than a JOSS requirement, and made Authentext automation's selected-pattern
  coverage explicit.
- Reframed the JOSS worked example's reduced-form scenario as value
  realisation rather than intervention uptake, clarified its study model,
  timing, units, Monte Carlo uncertainty, and deterministic seeds, and aligned
  the generated figure and machine-readable outputs.
- Rewrote the JOSS adaptation for applied researchers, led with the decision
  problem and results, narrowed the R and Julia claim to shared scalar EVPI,
  simplified the Rust design account, and revised the health figure with
  plain-language panel questions and labelled values.
- Corrected the JOSS readiness and independent-validation records to distinguish
  reproducible near-term significance from the current single-author
  community-engagement gate.
- Moved current Python runtime classification to additive v2 policy manifests,
  preserving the byte-for-byte immutable v1 contract while covering the
  optional ingestion adapters.

### Fixed

- Made the installed R binding smoke test portable to Windows PowerShell by
  installing through `Rscript` rather than the conflicting `R` alias.
- Distinguished internal review evidence under `docs/reviews/` from
  reader-facing documentation governed by the Astro content-tree contract.
- Corrected stale public documentation links, removed a nonexistent Python
  EVSI API example, and replaced architecture claims that exceeded the
  implemented Python, R, and Julia surfaces.
- Made full unit and coverage lanes fetch release tags before validating the
  checked-in immutable release-evidence manifest.

### Removed

- Removed the obsolete local `paper/paper.tex` manuscript and added an
  assurance check that `paper/main.tex` remains the only top-level manuscript.
- Removed the internal acknowledgements placeholder, unused abbreviations, and
  uncited bibliography records from the preprint.
- Removed internal author-review and automated-submission disclaimers from the
  reader-facing preprint.
- Removed the obsolete Quarto/JSS paper configurations, generated manuscript
  sources, duplicate bibliography variants, and tracked paper PDFs.
- Removed the artificial-intelligence usage disclosure from the preprint.

### Added

- Added a Rust-owned analytical normal--normal EVSI calculation, a public
  Python adapter, prespecified analytical and nested-simulation recovery tests,
  and a fixed-seed worked example that now uses the package calculation.
- Added eight-role JOSS screening, editorial, scientific, reproducibility,
  accessibility, and sentence-level review records with a fail-closed
  synthesis and explicit external gates.
- Added cross-file JOSS preflight checks for CFF and CodeMeta release metadata,
  including version, repository, licence, URL, ORCID, release, and download
  identity checks, and run the hosted JOSS build when either metadata file
  changes.
- Added current-format JOSS paper content, concrete research-use and
  software-design evidence, transparent AI disclosure, a Software Heritage
  citation, a fail-closed manuscript validator, and a pinned Open Journals
  draft build.
- Added bootstrap simulation-uncertainty intervals, prespecified one-way
  sensitivity analysis, and machine-readable result files for the preprint's
  synthetic health example.
- Added track-level GitHub issue, native subissue, Project 28, and evidenced
  pull-request cross-references for every Conductor track, with an automated
  repository completeness validator.
- Added a versioned, Arrow-backed normalized dataset contract, explicit VOI
  bindings, deterministic input digests, and safe Arrow IPC interchange.
- Added decoupled built-in Croissant ML and Frictionless Data Package CSV
  providers with fail-closed local source access and `voiage ingest` inspection
  and normalization commands.
- Added normalized-input provenance propagation from prepared datasets through
  analysis specifications, runtime contexts, diagnostics, and result evidence.

- Added an explicit normal--normal sampling and posterior model for the worked
  example's expected value of sample information, together with a compact
  assumptions table, vector figure, numerical results, conclusion, and code
  and data availability statement.
- Added a deterministic synthetic health-service worked example to the
  preprint, with decision-uncertainty, research-priority, and study-value
  visualizations generated from the public analysis interface.
- Added cross-referenced glossary and abbreviation end matter to the preprint,
  with every abbreviation expanded at first use.
- Added a review-complete arXiv draft with verified VOI references, equations,
  an explicit Rust/Python/R/Julia binding boundary, and deterministic Textstat
  evidence generated from the canonical PDF.
- Added a canonical authored-LaTeX manuscript, deterministic arXiv source
  packaging, TeX Live compatibility matrix, LaTeX and PDF assurance, semantic
  HTML validation, cleaner/collector comparison, and pinned SourceRight and
  Authentext provenance tooling.

### Changed

- Replaced independent marginal two-loop EVSI updates with a joint
  multivariate-normal contract that uses the same fitted prior for current,
  predictive, and posterior calculations; added guarded covariance algebra,
  genuine Gaussian simulation draws, explicit custom study-model callbacks,
  operational loop controls, and diagnostic warnings; and marked generic
  estimators without complete method-specific validation as non-stable.
- Rewrote the JOSS paper around applied research decisions and verified health
  example results; bounded cross-language and impact claims; corrected the
  related-software comparison, maturity taxonomy, declarations, and
  availability section.
- Reconciled method maturity with the governed planned, experimental,
  fixture-backed, and stable promotion ladder while keeping approximation and
  backend dependence on separate metadata axes.
- Repaired the installed R package's native EVPI symbol resolution and added a
  genuine installed-package test against the Rust shared library.
- Corrected the R vignette packaging contract so clean package checks do not
  attempt to activate a developer-specific Python environment.
- Documented the Julia binding's required native library build and the
  remaining Julia artifact/JLL gate before standalone General installation.
- Consolidated the preprint around the decision problem, information measures,
  worked example, applications, limitations, and conclusion; labelled
  equations for robust cross-references; strengthened direct methodological
  citations; and standardised Australian/British spelling.
- Retitled the preprint “voiage: Value of Information for Research,
  Implementation, and Decision Making”.
- Renamed the preprint's opening section from “Summary” to “Introduction”.
- Integrated the manuscript backlog into the active registry-readiness
  Conductor track, GitHub's native issue hierarchy, and Project 28.
- Softened prescriptive wording throughout the preprint and recast analytical
  recommendations as assumptions, interpretations, or optional checks.
- Added relevant prior work by the author on analytical perspective, genomic
  microcosting, funded-test uptake, and diffusion-based budget impact, while
  excluding unrelated publications and software repositories.
- Rebalanced the arXiv manuscript toward economics and data science, with
  expanded treatment of opportunity loss, research versus implementation,
  population scaling, heterogeneity, equity, perspective, model uncertainty,
  timing, and applied decision examples.
- Rewrote the manuscript's architecture, assurance, and method-status
  explanations in plain language for applied researchers and removed PyO3,
  C-ABI, and other developer plumbing from the reader-facing narrative.
- Reworked the public README and repository profile around the verified v1.0
  architecture, language boundaries, package availability, testing controls,
  documentation, citation, archival evidence, and remaining external gates.
- Removed promotional ecosystem comparisons and claims that overstated the
  current Rust migration or cross-language API parity.
- Narrowed manuscript capability, novelty, application, and architecture
  statements to the evidence demonstrated by the implemented methods,
  maturity labels, and current hybrid Rust/Python boundary.
- Refocused the preprint on the decision, domain, and evidence problems solved
  by the stable and maturity-labelled VOI method families, with explicit limits
  around novel frontier formulations.
- Aligned the preprint title and author affiliations with the author's existing
  `foi-o` and `vop_poc_nz` manuscript records.
- Made `paper/main.tex` the authoritative preprint while retaining `paper.md`
  as the JOSS adaptation and keeping authenticated submission decisions human.

### Fixed

- Kept analytical and generic EVSI sample-size conversion failures inside the
  package `InputError` boundary, and added direct regression evidence that
  negative nested Monte Carlo estimates remain untruncated with convergence
  and custom-model-coherence guidance.
- Replaced two mismatched JOSS bibliography records with authoritative PubMed
  metadata and added a preflight failure for placeholder author lists.
- Aligned the v1 programme status test with the registry's active
  research-readiness marker.
- Corrected `DecisionAnalysis.enbs()` to accept an EVSI estimate, preserve
  signed ENBS, and subtract total research cost after population scaling.
- Restricted the arXiv upload archive to the canonical manuscript sources,
  excluding duplicate manuscripts, PDFs, and nested build artifacts.
- Revised the manuscript after independent arXiv, JOSS, statistical, and
  research-software review, narrowing estimator, maturity, binding, equity,
  implementation, and cross-domain claims to demonstrated behavior.
- Numbered manuscript references by first appearance rather than alphabetically.
- Aligned the arXiv workflow with the repository's pinned uv frontier and
  corrected the retained Julia release test to reflect read-only release jobs.
- Made publication dispatches consume the already staged and reviewed draft
  artifacts without rebuilding or clobbering them, so exact digest approval
  remains valid even when a platform linker is not byte-reproducible.
- Isolated private-draft retrieval and digest validation in a short-lived
  broker job, keeping registry OIDC publication jobs read-only for contents.
- Bound draft-broker GitHub CLI calls to the explicit repository context so
  they work without an unnecessary source checkout.

## [1.0.0] - 2026-07-22

### Removed
- Removed the conflicting pure-Python Conda recipe; the canonical
  `conda-recipe/` now builds the native Maturin/Rust distribution.
- Removed four unreferenced ad-hoc validation and benchmark scripts that
  duplicated the governed tox, Astro, benchmark, and hosted workflow gates.
- Removed unsupported, unreferenced Python 3.9 runtime container recipes and
  the mutable Python 3.11 devcontainer; v1 supports Python 3.12--3.14 and its
  release artifacts are the signed Maturin packages rather than container
  images. Removed their stale compose, deployment-guide, and repository-map
  references at the same boundary.
- Removed an unreachable legacy Python structural-EVPPI kernel that remained
  after the authoritative Rust result return.
- Removed the private Python incremental EVPI kernel and the default EVPPI
  native-absence fallback; stable EVPI and default EVPPI now execute in Rust
  and fail closed when the native capability is unavailable.
- Removed obsolete generated completion reports and paper-status mirrors; the
  roadmap, Conductor registry, release evidence, and paper sources are now the
  authoritative status records.
- Removed the duplicate standalone Markdown documentation tree after migrating
  unique best-practice, validation, ecosystem, dependency, and frontier notes
  into the authoritative Astro/Starlight content collection.
- Removed the Python EVPI, CEAF, and dominance numerical fallbacks from the
  stable public paths; these operations now fail closed when the Rust core is
  unavailable rather than silently re-entering duplicate numerical policy.
- Removed Python efficient-linear, moment-based, and regression EVSI fallbacks;
  missing-native paths fail closed and rank-deficient designs are handled by
  the native rank-aware solver.
- Removed stale `conductor/tracks/dataset-registry-and-example-corpus_20260625/` and
  `conductor/tracks/voi-frontier-architecture-dependency-governance_20260625/`
  directories after archiving to `conductor/archive/`.
- Added `conductor/setup_state.json` to `.gitignore` as Conductor tool runtime state.

### Added
- Added an evidence-gated research-software registry track linking Software
  Heritage, RRID, and JOSS deliverables after the immutable v1.0 release.
- Added a validated registry-readiness handoff recording the current Software
  Heritage absence and the external SciCrunch/RRID and JOSS gates.
- Added Astro-native best-practice, validation-evidence, ecosystem-boundary,
  and frontier-method maturity pages with drift tests enforcing Astro as the
  sole user-documentation source.
- Added an executable v1 extension policy that classifies every methods module
  outside the stable Rust facades as an optional or experimental extension;
  advanced binding methods no longer have an implicit stable-core status.
- Added the canonical v1 retained-binding matrix at
  `specs/v1/binding-matrix.json` with executable drift coverage for all seven
  supported surfaces, Rust execution authority, registry targets, tag
  patterns, shared fixtures, and external gates.
- Added a versioned Rust/PyO3 regression aggregation kernel for callback-driven
  EVSI; Python retains trial simulation and model callbacks while the native
  numerical contract fails closed for unavailable or rank-deficient builds.
- Added Pydantic v2 structured logging with JSONL, run IDs, bound context, and
  backward-compatible CLI human logs; added Pixi/uv task parity, BasedPyright
  ratcheting, Scalene artifacts, and manually dispatchable expensive CI lanes.
- Added explicit UTF-8 CLI JSON reads and LF checkout policy for byte-stable
  evidence fixtures on Windows and Unix.
- Added versioned Arrow IPC and Parquet perspective fixtures with stable schema
  fingerprints, LF-normalized evidence hashing, PyArrow/Polars and
  cross-process conformance tests, relative serialization regression guards,
  weekly dependency-frontier verification, and non-blocking Python 3.14t CI.
- Routed the public moment-based EVSI estimator through the versioned Rust
  kernel with strict result-envelope validation and a rank-deficiency/native-
  absence compatibility fallback to the NumPy reference implementation.
- Added an optional validated seed contract for Python two-loop EVSI with local
  RNG isolation and reproducibility tests; `n_inner_loops` remains explicitly
  compatibility-only until its semantics are implemented.
- Raised the optional `deep-learning` PyTorch floor to `2.13.0` and refreshed
  the lockfile to remove the known vulnerable torch range.
- Added versioned native EVSI benchmark regression budgets with CI enforcement,
  and routed the public deterministic efficient-linear EVSI path through the
  Rust kernel while retaining Python ownership for unsupported estimators.
- Added private runtime provenance schema v3 with RFC 8785 payload lineage,
  honest native-entry telemetry, immutable revision/tree and dirty-source
  identity, independently recomputable build IDs, and embedded fail-closed
  provenance for ordinary Git-less sdist builds.
- Added Cargo-authoritative maturin packaging with cp310 ABI3 wheels, clean
  dependency-resolving wheel and sdist-derived install tests, immutable-tag
  release artifacts, explicit platform-tag checks, TestPyPI smoke validation,
  and least-privilege staged publication. JAX, plotting, ecosystem, and
  performance capabilities now use governed optional extras; unused runtime
  dependencies were removed from the base package.
- Added the private maturin-built `voiage._core` PyO3 extension with ABI3
  support, Rust-owned CEAF and dominance result serialization, runtime build
  provenance and invocation counters, stable typed exception mapping, and
  clean installed-wheel validation. Numerical-kernel migration remains
  deferred to Phase 5.
- Added fail-closed Rust supply-chain policy, weekly Cargo dependency updates,
  Miri unsafe-boundary analysis, and an enforced 80% workspace line-coverage
  gate with a retained Cobertura report. Local Phase 3 coverage is 92.67%.
- Added validated typed construction paths for all six canonical Rust result
  DTOs and fixed-width stable wire counts with checked host-size conversions.
- Added a versioned, namespaced C ABI infrastructure contract with fixed-width
  self-describing structures, opaque token lifecycle primitives, bounded
  caller-owned error transport, panic containment, a versioned consumer header,
  canonical symbol and layout baselines, fail-closed C11/C++17 smoke consumers,
  Linux sanitizer coverage,
  and Linux, macOS, Windows, and Rust 1.85 verification. Numerical operation
  exports remain deferred until their Phase 5 parity and profiling gates pass.
- Added fail-closed Rust v1 domain contracts for validated decision problems,
  numerical primitives, samples, strategies, diagnostics, reproducibility,
  machine-readable errors, and all six canonical result payloads. Added the
  missing Python `NumericalError` and `SerializationError` contract classes.
- Added the production seven-crate Rust workspace with explicit core and leaf
  adapter boundaries, a Rust 1.85 MSRV, centralized lint policy, executable
  architecture tests, and Linux, macOS, and Windows CI coverage. The existing
  `bindings/rust` crate remains a temporary compatibility facade during staged
  migration.
- Added stable CEAF and dominance result schemas, strict compatibility-policy
  schema validation, non-finite and deterministic fixture evidence, and
  normative dimension and backend exception behavior.
- Added a normative cross-surface v1 SemVer and deprecation policy with a
  two-minor-release and six-month minimum migration window, next-major removal,
  executable evidence requirements, and explicit experimental exclusions.
- Added language-neutral executable compatibility fixtures for stable-core
  normal, edge, and invalid behavior, with a reusable reference runner for
  downstream bindings.
- Added a machine-readable normative v1.0 API contract that classifies public
  symbols by stability and freezes the supported runtime, numerical behavior,
  errors, method shapes, schemas, diagnostics, reporting, provenance, plotting,
  and CLI guarantees targeted by the Rust-core migration.
- Added a conda-forge-ready `0.2.1` recipe pinned to the published source
  distribution hash, current runtime constraints, and Python 3.10–3.14 build
  variants; the recipe passes a local conda-build package test.

- Added explicit agent context-loading order, a repository context map, and a
  solo-maintainer merge policy; the fail-closed harness now protects these
  governance surfaces from disappearing.

- Added discrete GPU/CUDA benchmark packet validation for CPU comparison,
  transfer and compile overhead, result parity, CPU fallback, and explicit
  Colab/cloud runner blocks; T4 visibility alone does not prove speedup.
- Added Apple Metal/MPS benchmark packet validation with CPU reference, result
  parity, CPU fallback, and explicit unavailable-hardware status; no Apple
  speedup claim is made without production evidence.
- Added CPU cluster benchmark evidence packets and validation for single-process
  references, local scheduler smoke checks, and explicit multi-node capacity
  gates; local parallel execution does not imply cluster speedup.
- Added a production-speedup evidence schema, deterministic packet validator and
  CPU/backend handoff states; accelerator promotion and HPC-native claims remain
  gated on reviewed production-scale measurements.
- Added fixture-backed adaptive learning and bandit VOI with UCB, Thompson, and epsilon-greedy policies, sequential allocation diagnostics, CLI support, and explicit stable-promotion gates.
- Added fixture-backed ambiguity and distribution-shift VOI with robust
  radius scoring, source-target drift sensitivity, scenario regret, CLI support,
  and explicit parity/open-data stable-promotion gates.
- Added a fixture-backed equity-information VOI runtime, CLI, deterministic
  contract, subgroup allocation diagnostics, and explicit parity/open-data
  promotion gates. The method remains fixture-backed pending external evidence.
- Archived the implementation-strategy comparison VOI track after completing
  its fixture-backed runtime, CLI, governance registration, coverage
  hardening, and hosted CI slice; strategy-specific evidence, parity, and
  mature approval remain gated.
- Added a fixture-backed implementation-strategy comparison VOI runtime and
  CLI for uptake, adherence, coverage, delay, scale-up cost, adoption
  uncertainty, and population-impact diagnostics. Strategy-specific evidence,
  parity, and stable promotion remain explicit gates.
- Archived the monitoring and surveillance VOI track after completing its
  fixture-backed runtime, CLI, governance registration, and hosted CI slice;
  open-data attribution, parity, and mature approval remain gated.
- Added a fixture-backed monitoring and surveillance VOI runtime and CLI for
  periodic signal detection, stopping rules, decision revision, delay, and
  false-signal diagnostics. Open-data attribution, parity, and stable
  promotion remain explicit gates.
- Archived the expert-elicitation and evidence-synthesis VOI track after
  completing its fixture-backed runtime, CLI, evidence manifest, and hosted CI
  slice; attribution, parity, and mature approval remain gated.
- Added a fixture-backed expert-elicitation and evidence-synthesis VOI runtime
  with calibration/disagreement diagnostics, CLI support, and explicit
  attribution/parity gates.
- Archived the computational VOI and model-refinement track after completing
  its fixture-backed runtime, CLI, evidence manifest, and hosted CI slice;
  profiling, parity, and mature approval remain gated.
- Added a fixture-backed computational VOI and model-refinement runtime with
  compute-budget, approximation-error, refinement-weight, and CLI diagnostics;
  profiling, parity, and mature approval remain gated.
- Archived the data-quality, measurement-error, privacy, and linkage VOI
  track after completing its fixture-backed runtime, CLI, evidence manifest,
  and hosted CI slice; open-data attribution, parity, and mature approval
  remain gated.
- Added a fixture-backed data-quality, measurement-error, privacy, and linkage
  VOI runtime with CLI support and explicit parity/open-data gates.
- Archived the causal transportability VOI track after completing its
  fixture-backed Python runtime, CLI, evidence manifest, and hosted CI slice;
  open-data attribution, parity, and mature approval remain gated.
- Added a fixture-backed causal-identification, transportability, and
  external-validity VOI runtime with CLI support and explicit open-data and
  cross-language parity gates.
- Archived the dynamic real-options VOI track after implementing its staged
  runtime and CLI and passing hosted CI; retained longitudinal-data, parity,
  and mature approval as explicit gates.
- Added a fixture-backed dynamic real-options VOI runtime and CLI supporting
  staged evidence, delay, discounting, irreversibility, policy lock-in,
  option/waiting value, robust/Pareto strategy diagnostics, and explicit
  maturity evidence. Longitudinal open-data and cross-language parity remain
  gated.
- Archived the perspective-uncertainty VOI track after completing its
  seven-perspective evidence slice and hosted CI validation; retained
  real-data attribution, parity, and mature approval as explicit gates.
- Added a seven-perspective Value of Perspective catalog covering payer,
  societal, patient, provider, regulator, equity-weighted, and custom views,
  with hash-pinned maturity evidence and an explicit real-data attribution
  gate. The method remains fixture-backed pending parity and review.
- Archived the distributional and implementation VOI promotion track after
  adding open-data evidence with provenance and passing hosted CI; retained
  cross-language parity and stable approval as explicit external gates.
- Added provenance-preserving open-data snapshots for the experimental
  distributional and implementation-adjusted VOI contracts, including source
  URLs, licenses, reproducible selection rules, hashes, and explicit proxy
  limitations. Cross-language parity and stable promotion remain gated.
- Added experimental, NumPy-only interfaces for expected information gain,
  cost-aware Bayesian experimental design, active-learning batch selection,
  and amortized EVSI summaries. Heavy Bayesian and simulation-based-inference
  backends remain optional and evidence-gated.
- Added a machine-readable frontier stable-promotion evidence matrix and
  validator. Frontier families remain fixture-backed or experimental until
  cross-language parity, documentation, migration guidance, and explicit
  promotion evidence are available.
- Completed the shared code-scanning rollout by enforcing the pinned
  organization gate after both CodeQL and OpenSSF Scorecard SARIF uploads.
- Archived all completed Conductor track records under `conductor/archive/` and
  updated the regression tests and integration documentation to read those
  historical records from their canonical archived locations.
- Updated the Python and Starlight documentation dependency lockfiles to
  patched releases for the current Dependabot advisories, including the
  critical Jupyter Server advisory, and added a pnpm esbuild override to keep
  all resolved documentation builds on the patched release.
- Updated the Starlight configuration for its current social-link and sidebar
  APIs, preserving a clean Astro check and static documentation build after
  the security upgrade.
- Added a fail-closed repository harness for workflow permissions, immutable
  GitHub Action pins, required governance files, and security workflow
  presence; wired it into tox and contributor documentation.
- Added dependency review, OpenSSF Scorecard, Zizmor workflow auditing,
  Dependabot configuration, and release artifact provenance attestations.
- Hardened existing GitHub workflows with least-privilege permissions, pinned
  action commits, and a repaired blocking CodeQL alert gate.
- Added a pre-silicon FPGA/ASIC evidence harness with a deterministic
  fixed-point EVPI-style RTL kernel, CPU fixture bundle, manifest generator,
  committed probe manifests, and a GitHub Actions smoke workflow for free-runner
  evidence collection.
- Added a Colab accelerator validation notebook that can be uploaded with
  `colab-cli` to check JAX CPU/GPU/TPU device visibility, EVPI parity, and the
  explicit FPGA/ASIC placeholder-adapter contract.
- Added the captured Colab T4 GPU and v5e TPU evidence packets under the HPC
  acceleration abstraction handoff so hardware-backed validation results are
  available in the repository.
- Updated the HPC roadmap, accelerator contract, distribution contract, and
  Conductor feasibility records so they cite the actual Colab CPU/GPU/TPU
  evidence without overstating production accelerator readiness.
- Cleaned the HPC tracking records so FPGA is included in the shared
  accelerator abstraction scope, Colab packets are described as visibility and
  parity evidence rather than throughput packets, and completed spec-track
  metadata no longer conflicts with the track registry.
- Marked the historical TPU and ASIC feasibility records as superseded so the
  archived roadmap and track pages clearly point to the current hardware-
  dependent follow-up state.
- Clarified the Conductor registry so TPU feasibility is backed by compact
  Colab runtime evidence, while ASIC feasibility remains complete and the
  separate ASIC implementation lane stays open only for placeholder/runtime
  follow-up.
- Repointed the HPC accelerator docs from the old feasibility links to the
  current TPU and ASIC implementation track locations.
- Clarified that GitHub CI covers CPU-first and distributed CPU paths while
  FPGA and ASIC remain deferred hardware-backed follow-up work.
- Added explicit later-action notes to the FPGA and ASIC working notes so the
  remaining hardware-dependent work can be resumed cleanly when devices are
  available.
- Clarified the HPC distribution contract so FPGA and ASIC are documented as
  explicit placeholder schedulers rather than hidden runtime claims.
- Added `scheduler_is_placeholder` to the distributed config template so the
  generated config matches the CLI payload contract.
- Added a `scheduler_is_placeholder` flag to the distributed CLI payload so
  FPGA and ASIC placeholder backends are visible in machine-readable output.
- Clarified that the FPGA and ASIC scheduler names are placeholder adapters in
  the public performance guide and developer accelerator guide.
- Added a placeholder-adapter detection helper so unsupported FPGA/ASIC
  scheduler names can be identified programmatically.
- Updated the HPC-native roadmap wording so FPGA and ASIC are clearly marked
  as explicit adapter placeholders with real runtimes still pending.
- Added an execution-adapter discovery helper so the supported scheduler names
  are enumerated consistently across the CLI and parallel module exports.
- Aligned the FPGA and ASIC Conductor plans and registry notes with the
  explicit placeholder adapters and their documentation.
- Added CLI help and config-template coverage for the explicit FPGA/ASIC
  scheduler placeholders so the new adapter names stay visible to users.
- Aligned the open FPGA and ASIC Conductor tracks with the new explicit
  adapter placeholders so their remaining runtime and evidence tasks stay
  clearly open.
- Added explicit `fpga` and `asic` execution-adapter placeholders with
  deterministic `NotImplementedError` failures so the remaining accelerator
  lanes have a stable code surface without claiming unsupported runtimes.
- Clarified the remaining FPGA and ASIC track working notes so the open
  implementation lanes explicitly record their runtime/toolchain blockers.
- Archived the umbrella HPC capability implementation program and the CPU
  cluster parallelism implementation track after completing the CPU cluster,
  Metal, GPU, TPU, FPGA, and ASIC lane setup work.
- Added a new Conductor track `binding-registry-live-verification_20260511` with
  a machine-readable registry-audit snapshot so live Python, R, Julia,
  TypeScript, Go, Rust, and .NET release confirmations are tracked as explicit
  evidence.
- Added the registry evidence refresh utility
  (`scripts/refresh_binding_registry_audit.py`) with offline refresh support and
  schema fields for `checked_at` and `evidence_confidence`.
- Added a dedicated
  Astro HPC acceleration contract reference
  that defines the shared GPU/TPU/FPGA/ASIC abstraction decision and benchmark
  contract.
- Added the missing `tests/test_r_release_workflow.py` contract test so all
  non-Python binding releases have explicit workflow assertions.
- Added a new Conductor track `hpc-acceleration-abstraction-contract_20260511`
  to lock a shared GPU/TPU/FPGA/ASIC acceleration policy before expansion
  beyond Apple Metal.
- Updated the Apple Metal Phase-3 handoff guide to the current unified review packet
  schema produced by `compile_phase_3_handoff_packet`, including a single
  top-level `benchmarks` packet for scalar and memory and explicit `apple_metal`
  status handling.
- Updated the accelerator track registry with explicit in-progress status for
  discrete GPU, TPU, and ASIC feasibility tracks and added a Phase-3 evidence
  manifest to the Apple integrated GPU optimization track that points to existing
  CPU-reference proof artifacts.
- Added a memory/throughput benchmark helper for the Apple Metal prototype so the committed Apple workloads can be compared against the same cold/warm sample shape used by the Rust baselines.
- Added an optional Apple Metal backend prototype that routes EVPI and ENBS-style reductions through a PyTorch MPS path on Apple Silicon when the runtime supports it.
- Added a dedicated Apple Metal backend prototype track so the Apple integrated GPU benchmark step has a real device-backed implementation to measure against the committed CPU baselines.
- Added a live registry audit note and test that records the current published state for the language bindings, including the packages that still return 404 or no released versions.
- Added HPC-native roadmap baseline anchors, Apple Metal adapter strategy guidance, and Apple deployment requirements in the public guide so the first accelerator track has a concrete CPU comparison set and contract-preserving execution guidance.
- Published the HPC-native enablement roadmap with Apple-first baseline references in the developer guide and recorded the umbrella roadmap track completion.
- Added a .NET release workflow contract test and clarified the binding submission checklist so the thin adapter role and NuGet publish path are explicit.
- Added a Rust release workflow contract test and clarified the binding submission checklist so the canonical core role and crates.io publish path are explicit.
- Added a Go release workflow contract test and clarified the binding submission checklist so the thin adapter role and module-proxy indexing path are explicit.
- Added a TypeScript release workflow contract test and clarified the binding submission checklist so the thin adapter role and automated npm provenance path are explicit.
- Added a Julia release workflow contract test and clarified the binding submission checklist so the thin adapter role and the external Julia General registry boundary are explicit.
- Added an R release workflow contract test and clarified the binding submission checklist so the thin reticulate bridge role and the external CRAN/r-universe boundary are explicit.
- Added the SOTA strategy orchestration guide and archived track to codify the dependency graph, shared gates, and parallel lanes for the packaging, HPC, Rust-core, and docs strategy work.
- Marked the packaging, HPC, Rust ABI, and polyglot docs strategy tracks complete and summarized the current-state / future-state guidance in the roadmap.
- Recorded the Python cleanup-against-spec completion in the track docs, including the stable v1 compliance result, the EVPPI raw-dict compatibility alias migration note, and the deliberate follow-up boundary around xarray/JAX/Arrow/pandas cleanup.
- Added a binding submission checklist that separates in-repo publishing automation from external registry-side submission steps for Python, R, Julia, TypeScript, Go, Rust, and .NET.
- Added an explicit HPC distribution contract page and a new Conductor release program with child tracks for Python, R, Julia, TypeScript, Go, Rust, and .NET submission readiness.
- Added an HPC-native enablement roadmap with Apple integrated GPU, discrete GPU, TPU, and ASIC child tracks to stage accelerator work before claiming HPC-native status.
- Reordered the roadmap so registry deployment completion is the prerequisite for the HPC-native enablement stage.
- Added a Python release workflow contract test and clarified the checklist so the Python façade is explicitly called the stable release surface.

- Added the community support surface with `SUPPORT.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, a support-question issue template, and contributor-facing
  links from the main docs.
- Added a repository-local version synchronization policy and validator so
  `pyproject.toml` is the canonical release version source and the binding
  manifests, tox, and CI stay in lockstep.
- Reflected the implemented preference / individualized-care runtime, CLI
  surface, and fixture-backed conformance contract in the roadmap and backlog
  so the frontier status now distinguishes the live interface from the
  remaining cross-language follow-through.
- Added CLI entrypoints for the model-validation and threshold / robust
  frontier methods, plus the matching advanced-VOI and migration-guide
  examples.
- Added two new Conductor implementation tracks for the remaining frontier
  work: model-validation VOI and threshold / robust VOI.
- Marked the model-validation and threshold runtime plus fixture-backed
  conformance slices complete in the roadmap and backlog, leaving CLI
  integration as the remaining open step.

- Reconciled the Rust numerics and profiling track bookkeeping so the open work now reads as EVPPI, EVSI/frontier-adjacent kernels, and the remaining profiling measurement and guidance phases rather than stale placeholders.
- Added a Rust-core migration program to the Conductor backlog with separate tracks for the migration foundation, domain model, numerics engine, profiling/backends, and bindings/release adaptation.
- Added a new Conductor track for publication-quality R package documentation, including a PDF reference manual and a narrative vignette path.
- Added a new Conductor track for a polyglot tutorial surface so Python notebooks, R long-form docs, and binding-specific walkthroughs stay aligned.
- Added focused CLI branch coverage tests for the helper utilities, calibration/observational paths, sequential and NMA branches, adaptive and portfolio branches, and the plot command family.
- Tightened the CLI integration slice with a registry-level command-surface assertion and a backend-consistency integration test that checks the EVPI workflow against the NumPy/JAX calculation path.
- Added an engineering VOI tutorial notebook and refreshed the examples index so the tutorial set now covers financial, environmental, engineering, and JAX performance scenarios alongside the validation notebooks.
- Added the remaining validation and tutorial notebooks for network meta-analysis, structural VOI, engineering VOI, financial VOI, environmental VOI, and JAX performance, and verified the new notebooks execute.
- Expanded the Sphinx API reference coverage to include the remaining public `voiage.methods` submodules and configured autodoc mocks for optional dependencies.
- Wired the benchmark regression checks into CI and closed the pytest ignore-pattern bookkeeping in the CLI integration track.
- Added compact NMA and structural VOI validation notebooks under `examples/`,
  with runnable notebook executions and focused tests to keep the method
  validation slices aligned with the published APIs.
- Added runnable EVPI, EVPPI, EVSI, and getting-started notebooks, lightweight CLI benchmark/regression scaffolding for the core VOI methods, and a small CLI sample-input bundle.
- Added the core API extension-evolution contract and the missing user-facing method/reference pages for methods, plotting, CLI, data structures, and backends.
- Added the developer-guide architecture and how-to-contribute pages and wired them into the onboarding navigation.
- Added deterministic lifecourse EVSI and ENBS expectation payloads so the shared result-envelope fixture now covers all supported core result families.
- Added CLI property-based and fuzzing tests for the remaining invariant and malformed-input cases.
- Defined the core API method-metadata contract for capability, stability,
  and maturity labels, with an explicit approximation-status rule and
  matching schema/example coverage.
- Added a developer guide page for implementing new stable core VOI methods and linked it from the developer-guide navigation.
- Documented the core API fixture runner contract and CI strategy, including
  the smoke validator for fixture catalog layout and future binding invocation
  patterns for TypeScript, Go, and Rust.
- Defined the core API diagnostics contract for stable warning payloads,
  degraded-path reporting, and approximation caveats, with a matching
  schema/example pair and validator coverage.
- Added the core API conformance-fixture input bundle and a reusable fixture-case loader so the Phase 1 manifest now validates deterministic input/output pairs for the canonical v1 methods.
- Expanded the CLI integration suite to cover the experimental Value of Perspective command pair and aligned the help assertions with the exposed command surface.
- Clarified the polyglot release matrix and external binding track so the
  docs now distinguish automated in-repo publishing from registry-side
  dependencies such as conda-forge feedstocks, CRAN/r-universe, and the Julia
  General registry.
- Wired the polyglot release workflows so npm, crates.io, and NuGet publish on
  tag pushes, Go/Julia/R emit GitHub release archives, the Julia registry sync
  workflow is now scheduled, and the conda-forge feedstock updater now writes
  the correct release metadata.
- Expanded the supported Python matrix to 3.13 and 3.14, split the core
  JAX/NumPy/SciPy pins by Python version, and updated the local/CI runners and
  user-facing support docs to match.
- Added an optional uv-backed `nox` runner that mirrors the main tox sessions
  for local development.
- Promoted Value of Perspective to a fixture-backed frontier contract and
  aligned the runtime, schemas, fixtures, and tests with the committed
  screening-program conformance payloads.
- Expanded the frontier fixture registry and validator to include the new
  fixture-backed adjacent frontier families alongside the earlier experimental
  contract sets.
- Added deterministic fixture manifests and normative payloads for the
  adjacent frontier causal, data-quality, computational, and expert-synthesis
  contract families, and registered them in the frontier fixture registry.
- Added a shared adjacent-frontier maturity contract with maturity labels,
  fixture-backed criteria, next-step requirements, and CHEERS-VOI reporting
  conventions.
- Added an expert-synthesis frontier contract scaffold with schema and
  example payloads for elicitation costs and synthesis penalties.
- Added a computational frontier contract scaffold with schema and example
  payloads for compute budgets, approximation error, and refinement value.
- Added a data-quality frontier contract scaffold with schema and example
  payloads for acquisition costs, privacy constraints, measurement error, and
  linkage weights.
- Added a causal-transportability frontier contract scaffold with schema and
  example payloads for source-to-target population shifts, transport weights,
  and validity penalties.
- Marked the CHEERS-VOI reporting task complete after extending the shared reporting envelope to the remaining frontier families and fixture-backed contract payloads.
- Marked the dynamic real-options contract schemas, examples, fixtures, and track plan item as complete so the frontier backlog matches the committed artifacts.
- Added deterministic fixtures and a registry entry for the dynamic
  real-options frontier contract so it now participates in the shared
  frontier-fixture discovery layer.
- Added the dynamic real-options frontier contract scaffold, including
  versioned schemas, example payloads, and contract tests for staged-evidence
  and policy-lock-in decision timing.
- Marked the first-external-bindings release matrix and HEOR naming brainstorm
  items as track-backed work in the todo list now that their Conductor tracks
  exist.
- Registered the live ecosystem-module-incubation track in the Conductor
  registry so the active track list matches the actual track directories on
  disk.
- Added dedicated frontier tracks for dynamic real-options VOI and the
  remaining adjacent VOI extension families, so the roadmap backlog now maps
  to concrete track entries instead of only umbrella prose.
- Split the dynamic real-options and adjacent frontier tracks into
  family-level phases so each VOI variant now has its own contract, schema, and
  fixture path.
- Added a first-external-bindings Conductor track that defines the release
  matrix, CI/CD gates, and trusted publishing contract for Python, R, Julia,
  TypeScript, Go, Rust, and .NET bindings.
- Expanded the SOTA frontier track into explicit phases for dynamic real-
  options VOI and the remaining adjacent VOI extension families, and linked
  the roadmap phases back to the numerics, docs, CLI, and frontier track
  stubs that will implement them.
- Aligned the GitHub Actions Ruff gate with the repo's tox lint scope so the
  workflow checks `voiage` and `tests` instead of legacy root-level scratch
  scripts that are outside the supported lint surface, and corrected the Vale
  install target to the command package path used by the CI job.
- Added the planned threshold, tipping-point, and robust VOI contract
  scaffold, including versioned input/output schemas, illustrative example
  payloads, and a frontier doc note that frames the surface as
  sample-by-strategy-by-threshold-profile analysis.
- Added the planned model-validation VOI contract scaffold, including versioned
  input/output schemas, illustrative example payloads, and a frontier doc note
  that frames the surface as sample-by-strategy-by-validation-profile analysis.
- Added the planned preference heterogeneity and individualized care contract
  scaffold, including versioned input/output schemas, illustrative example
  payloads, and a frontier doc note that frames the surface as
  sample-by-strategy-by-preference-profile analysis.
- Added a SOTA VOI frontier track and research note, led by Value of
  Perspective and including planned distributional/equity VOI,
  implementation-adjusted VOI, preference-information VOI, validation VOI,
  threshold/tipping-point VOI, robust VOI, dynamic real-options VOI, and
  adjacent causal, data-quality, computational, and elicitation VOI extensions.
- Added an experimental Value of Perspective API, high-level
  `DecisionAnalysis` wrapper, CLI command, regret-matrix plot helper, and v1
  contract scaffold for comparing decisions across multiple perspectives.
- Added deterministic fixture manifests and exact input/output payloads for
  Value of Perspective, distributional/equity VOI, and implementation-adjusted
  VOI.
- Added a repository-level frontier fixture manifest validation test so the
  experimental contract directories are checked against real artifacts.
- Added a top-level frontier fixture registry manifest so the committed
  experimental contracts can be discovered from one place.
- Added a registry schema for the frontier fixture discovery layer and a test
  that validates the registry schema alongside the fixture manifests.
- Added a reusable `scripts/validate_frontier_contract.py` entrypoint for the
  frontier fixture registry and family manifests.
- Updated the top-level README and frontier research note to describe the
  registry-backed frontier contract layer.
- Wired the frontier contract validator into tox and CI so registry-backed
  frontier fixtures are checked in the normal quality gates.
- Updated the migration guide so the frontier table and roadmap context reflect
  the registry-backed experimental contracts.
- Added frontier examples to the canonical advanced VOI guide for Value of
  Perspective and distributional/equity VOI.
- Added explicit experimental API warnings to the frontier research note and
  advanced VOI guide.
- Added experimental distributional/equity VOI and implementation-adjusted VOI
  APIs, together with `DecisionAnalysis` wrappers, curated exports, and
  regression tests.
- Added deterministic experimental frontier contract files for distributional
  and implementation-adjusted VOI, including versioned schemas, README
  scaffolds, and example result payloads.
- Added shared CHEERS-VOI reporting payload helpers and attached them to the
  experimental Value of Perspective, distributional/equity VOI, and
  implementation-adjusted VOI results.
- Added the same CHEERS-VOI reporting payload helper to Value of Heterogeneity
  so the distributional frontier retains a consistent reporting baseline.
- Added the same CHEERS-VOI reporting payload helper to CEAF and dominance
  outputs so the core cost-effectiveness summary layer also carries the shared
  reporting baseline.
- Added shared CHEERS-VOI reporting payloads to the core scalar CLI outputs for
  EVPI, EVPPI, EVSI, and ENBS.
- Updated the tox coverage job to run the repository's verified pytest
  coverage command directly, so tox and the local suite now use the same
  verification path.
- Added Vale prose linting for Markdown and reStructuredText docs, with the CI
  job pointed at the real documentation paths and contributor guidance for the
  local command.
- Added ISPOR VOI and CHEERS-VOI references to the SOTA frontier track so the
  remaining frontier methods are anchored to method guidance and reporting
  standards.
- Added the HEOR module naming brainstorm track for `calibrate`, `evidence`, `process`, `report`, `registry`, `workflow`, `quality`, `engines`, and `heoml`, with PM4Py kept as an ecosystem-only process-mining capability.
- Linked the roadmap phases to their corresponding Conductor tracks so the
  remaining missing features are visible in one place.
- Refreshed the migration guide feature comparison so it reflects the current
  implemented method set, cross-language scaffolds, and roadmap context.
- Refreshed the top-level README feature matrix and roadmap summary to match
  the current implementation state and the active Phase 5/6 roadmap.
- Added the ecosystem incubation contract outline under `specs/ecosystem/`,
  including the HEOML `voiage` extension scaffold and planned fixture
  families for `lifecourse`, `innovate`, and `mars`.
- Added a compact deterministic `lifecourse` compatibility fixture bundle
  with net-benefit, parameter-sample, EVPI, and EVPPI reference payloads under
  `specs/integrations/lifecourse/v1/fixtures/normative/`.
- Added an illustrative `lifecourse` result-envelope contract with shared
  metadata fields for EVPI, EVPPI, EVSI, and ENBS payloads under
  `specs/integrations/lifecourse/v1/fixtures/illustrative/` and
  `specs/integrations/lifecourse/v1/schemas/`.
- Added explicit compatibility versioning and artifact-exchange validation
  guidance to the `lifecourse` integration docs, fixture manifest, and
  illustrative result envelope.
- Added the `specs/integrations/lifecourse/v1/` scaffold with examples,
  fixtures, and schema overlay placeholders for the future `lifecourse`
  compatibility contract.
- Added a planned `lifecourse` integration contract track and strategy document
  for consuming `lifecourse` PSA outputs through stable VOI artifacts rather
  than package internals.
- Documented the `lifecourse` integration profile as portable-artifact based,
  with pickle excluded from the shared compatibility contract.
- Identified HEOML as the candidate shared health-economic interchange profile
  for the future `lifecourse` and `voiage` handoff.
- Added an ecosystem-module incubation track and strategy for positioning
  `voiage` alongside `lifecourse`, `innovate`, `mars`, HEOML, and future
  sibling modules through optional artifact-first HEOR contracts.
- Expanded the core public API docstrings for EVPI, EVPPI, EVSI, ENBS, CEAF, CEAC, and the main schema/analysis types with NumPy-style sections and examples.
- Expanded the dominance, heterogeneity, portfolio, and dominance-plot public docs with full parameter, return, and notes sections.
- Expanded the adaptive-trial and structural-VOI public docs with full NumPy-style parameter and return sections.
- Expanded the calibration, observational, NMA, and VOI-curve public docs with fuller API-style sections and examples.
- Expanded the `DecisionAnalysis` wrapper docs so the top-level analysis methods now describe parameters, returns, and formulas in the public API surface.
- Expanded the network-meta-analysis implementation docs so the NMA entrypoints and helpers now have fuller NumPy-style sections.
- Documented the polyglot binding release matrix with tooling parity, registry/versioning expectations, and the logging policy for CLI/library output.
- Added a CLI-wide `--quiet` option that suppresses confirmation chatter while keeping the result output intact.
- Added a CLI-wide `--verbose` option that emits debug diagnostics to stderr without changing stdout result formatting.
- Added `voiage generate-config` so the CLI can emit JSON templates for common analysis inputs, starting with EVSI.
- Added working examples to the CLI help output for the result, plotting, and config-generation commands.
- Added a dedicated CLI e2e smoke-test file that exercises the full command surface through `CliRunner`.
- Added a CLI-wide `--format` option for text, JSON, and CSV output, with formatter coverage across the main result commands and plot summaries.
- Added a `--parameters-of-interest` alias for `voiage calculate-structural-evppi`, plus CLI wrappers for the existing CEAC, CEAF, VOI-curve, and dominance plotting APIs.
- Added `voiage plot-ceac`, `voiage plot-ceaf`, `voiage plot-voi-curves`, and `voiage plot-dominance` CLI commands for the existing plotting APIs.
- Added `voiage calculate-adaptive-evsi`, `voiage calculate-portfolio-voi`, and `voiage calculate-sequential-voi` as thin CLI wrappers over the adaptive, portfolio, and sequential VOI methods.
- Added `voiage calculate-enbs` with direct or file-backed EVSI input parsing and optional result-file output.
- Added curated top-level `voiage` package exports for `DecisionAnalysis`, schema types, and core methods, plus a `__version__` attribute from package metadata.
- Added `DecisionAnalysis` wrappers for CEAF, dominance, Value of Heterogeneity, and portfolio VOI so the new methods are reachable through the high-level analysis surface.
- Added exact dynamic-programming portfolio VOI optimization with budget-constrained selection, dependency-group value discounting, and regression coverage against greedy misses.
- Added Value of Heterogeneity calculation for subgroup-specific decisions, numeric subgroup binning, and subgroup VOH plotting.
- Added strong/extended dominance analysis, ICER calculation helpers, cost-effectiveness frontier extraction, and a dominance plot helper.
- Added Cost-Effectiveness Acceptability Frontier (CEAF) calculation and plotting helpers with uncertainty bands and export coverage.
- Added efficient PSA-regression and moment-based EVSI approximation methods, including a `voiage calculate-evsi` CLI command with method selection.
- Added a built-in observational study VOI modeler for explicit net-benefit or cost/effect PSA samples, including sample-size and bias-strength uncertainty adjustment.
- Added targeted branch coverage for schema, backend, structural VOI, config, financial-risk, healthcare, memory-optimization, and network meta-analysis paths, and enabled branch-aware coverage gating at 90%.
- Added initial TypeScript, Go, Rust, Julia, and .NET 11 binding package scaffolds, plus GitHub Actions CI/release workflows for npm, Go modules, crates.io, Julia package validation, NuGet, and the existing R package.
- Archived and marked complete the Python cleanup against spec track.
- Added regression coverage confirming chunked EVPPI evaluation matches the unchunked path.
- Added regression coverage for the TreeAge invalid XML fail-soft path and its warning emission.
- Added regression coverage for the curated `__all__` exports on `voiage.backends` and `voiage.methods`.
- Added regression coverage for the full versioned core API schema/example contract matrix.
- Removed an invalid EVPPI regression that assumed raw dictionary parameter samples were supported.
- Added deterministic provenance metadata validation for normative core API fixtures in the versioned manifest.
- Added normative and illustrative CEAC conformance fixtures under `specs/core-api/fixtures/v1/` and registered them in the versioned manifest.
- Added a stable core API CEAC result contract with a versioned schema, example payload, and validator coverage.
- Synchronized the core API v1 README indexes with the CEAC result schema and example contract.
- Synchronized the core API v1 schema README index with the full contract matrix.
- Seeded the illustrative EVSI conformance fixture under `specs/core-api/fixtures/v1/illustrative/` and registered it in the versioned manifest.
- Seeded the normative and illustrative ENBS conformance fixtures under `specs/core-api/fixtures/v1/` and registered them in the versioned manifest.
- Seeded the illustrative EVPPI conformance fixture under `specs/core-api/fixtures/v1/illustrative/` and registered it in the versioned manifest.
- Seeded the first illustrative EVPI conformance fixture under `specs/core-api/fixtures/v1/illustrative/` and registered it in the versioned manifest.
- Seeded the first normative EVPI conformance fixture under `specs/core-api/fixtures/v1/normative/` and registered it in the versioned manifest.
- Seeded the normative EVPPI conformance fixture under `specs/core-api/fixtures/v1/normative/` and registered it in the versioned manifest.
- Seeded the normative EVSI conformance fixture under `specs/core-api/fixtures/v1/normative/` and registered it in the versioned manifest.
- Added the versioned core API fixture scaffold under `specs/core-api/fixtures/v1/`, including the initial manifest contract and validator coverage for the normative and illustrative subtrees.

- **Structural Uncertainty VOI Methods**:
  - `structural_evpi()`: Calculate Expected Value of Perfect Information for Model Structure
  - `structural_evppi()`: Calculate Expected Value of Partial Perfect Information for Model Structure
  - `structural_evpi_jit()`: JAX-accelerated version with JIT compilation
  - `structural_evppi_jit()`: JAX-accelerated version with JIT compilation
  - CLI commands: `voiage calculate-structural-evpi` and `voiage calculate-structural-evppi`
  - JSON config file support for defining multiple model structures

- **Network Meta-Analysis VOI Methods**:
  - `NetworkMetaAnalysisData`: Data structure for NMA inputs with validation
  - `calculate_nma_evpi()`: Calculate EVPI for Network Meta-Analysis
  - `calculate_nma_evppi()`: Calculate EVPPI for Network Meta-Analysis
  - CLI command: `voiage calculate-nma-voi`
  - Support for willingness-to-pay thresholds
  - Dictionary-to-NMA data conversion for ease of use

### Changed
- Disabled the package publication-age delay for the Astro release build while
  retaining the frozen lockfile, integrity checks, and explicit build allowlist.
- Removed a dead intermediate expression from the optional JAX EVPI adapter;
  the adapter now retains only the precision-scoped native calculation.
- Aligned Conductor product and technology guidance with Rust as the sole
  stable numerical execution authority, the retained thin bindings, the
  installed Astro toolchain, and the internal `publish = false` Rust workspace.
- Standardized all GitHub Actions checkout steps on the current pinned
  `actions/checkout` digest across CI, security, release, binding, evidence,
  documentation, and packaging workflows.
- Python package versions are now derived from release tags with
  `setuptools-scm`; binding manifests continue to track the latest released
  version.
- Registered the 32 genuine Conductor tracks in an explicit dependency-aware
  execution order, separated 10 externally blocked tracks from automatic
  selection, and archived two superseded umbrella/duplicate tracks.
- Completed and archived the strict CI/CD quality-gates Conductor track after
  refreshing its evidence against the full tox matrix and hosted security,
  benchmark, documentation, and CI checks.
- Reconciled the Conductor registry with all 45 active track directories in
  their original dependency-aware order and added a regression test requiring
  the registry and active directory set to remain identical.
- Made Astro/Starlight the sole documentation toolchain across CI, tox, nox,
  contributor guidance, and GitHub Pages; removed the legacy Sphinx build files
  and dependencies, repaired Astro 6 content discovery, and added a harness
  guard against reintroducing Sphinx build configuration.
- 🧹 Code Health: Removed a stale commented-out example block from `voiage/exceptions.py`.
- Avoided importing `ValueArray` at runtime when it is used only for static
  annotations in the basic VOI methods.
- Updated the protected `main` ruleset for a single-maintainer repository:
  pull requests, signed commits, linear history, resolved review threads, and
  required CI/security checks remain enforced without an impossible
  independent-approval requirement. The CodeQL required-check context now
  matches the workflow's emitted `CodeQL Analysis (python)` check.
- Added Dependabot cooldowns and replaced the third-party GitHub release action
  with the runner-provided `gh release` command across package release jobs.
- Hardened the release and verification checks by making the R binding release
  checklist test resilient to current wording, aligning the minimum-version tox
  environment with the declared JAX-compatible dependency floor, and preventing
  transient intersphinx inventory fetch failures from breaking the backup Sphinx
  docs gate.
- Added explicit TinyTeX setup to the R binding CI and release workflows so the
  required PDF manual artifact can be built on GitHub-hosted Linux runners.
- Made the calibration VOI modeler optional by defaulting to the built-in calibration modeler when no custom modeler is supplied.
- Replaced the JAX two-loop EVSI placeholder/fallback path with a real JAX-assisted posterior update and resampling implementation.
- Replaced the sequential VOI step-level EVPI variance heuristic with the standard `E[max NB] - max(E[NB])` calculation for explicit strategy payoff samples.
- Replaced stale legacy type-checker references with `ty` across the active tooling, contributor docs, and Conductor infrastructure plan.
- Consolidated security linting into Ruff's selected `S` rules and removed the standalone Bandit gate from active tooling.
- Stabilized the curated package exports for `voiage.core`, `voiage.methods`, and `voiage.plot`, and added regression coverage for package-level imports.
- Stabilized the top-level `voiage` package facade so importing `voiage` now exposes the main submodules directly, with regression coverage for the export surface.
- Added focused regression coverage for NMA CLI config validation and error branches.
- Added focused regression coverage for NICE HTA scoring and decision thresholds.
- Added central pytest test categorization in `tests/conftest.py`, automatically marking collected tests as `unit`, `integration`, or `benchmark` based on file naming conventions.
- Declared the `unit` pytest marker in project configuration to support marker-based collection and selection.
- Updated the legacy pytest section in `setup.cfg` to `tool:pytest` so modern pytest versions invoked via `tox` can parse repository configuration.
- Declared missing runtime dependencies for `psutil` and `typing_extensions` so tox-installed environments can import the shipped package successfully.
- Added `pytest-benchmark` to the tox test environment so benchmark-marked tests have their required fixture during suite execution.
- Updated `ValueArray.values` to return the underlying `xarray.DataArray` and added `numpy_values`, copy, subset, and equality helpers for schema-level interoperability.
- Updated decision-analysis and downstream method code paths to use raw NumPy access where numerical kernels require ndarray semantics.
- Fixed structural JAX EVPI aggregation, GPU backend detection/mockability, and memory-budget handling so the shipped test environment runs cleanly under `tox`.
- Added regression coverage for deterministic GPU helper paths in the backend layer, including GPU detection, memory-info reporting, batch flushing, and advanced-backend delegation.
- Normalized health-economic trial outputs to Python floats and added lightweight optional-dependency fallbacks for GAM and BART metamodels when the heavy native stacks are unavailable.
- Removed the temporary GPU-test xfail and hardened metamodel diagnostics and cross-validation edge cases so the `tox` suite completes without warning noise.
- Hardened the core analysis and clinical-trial kernels for JAX tracing, removed a NumPy alias warning, and kept the full `tox` suite green without warning output.
- Reorganized the Conductor track layout into spec-first tracks to support the planned core API, fixtures, and future language bindings.
- Clarified the EVPI/EVPPI validation notebook and marked the benchmark notebook TODO complete.
- Expanded regression coverage across deterministic public modules, including backend helpers, ecosystem-import/export paths, health-economics utilities, CLI flows, schema validation, and the fluent API.

- Migrated from pip/tox to uv for 10-100x faster dependency resolution
- Expanded Ruff configuration with comprehensive rule sets
- Standardized static type checking on ty
- Enhanced pre-commit hooks with ty, commitlint, shellcheck, vulture
- Added integration and E2E test structure with pytest markers
- Modernized CI/CD with uv caching, CodeQL, benchmark tracking
- Added Renovate configuration for automated dependency updates

### Fixed
- Patched the Astro validation toolchain's transitive `fast-uri` dependency to
  3.1.4, resolving CVE-2026-16221 before the v1.0 release.
- Added a directly linked private-vulnerability reporting path and continuous
  bounded `cargo-fuzz` coverage for stable Rust EVPI input handling, enforced
  by the repository harness and workflow-contract tests.
- Routed the computed coverage comparison revision through an environment
  variable before shell expansion, eliminating a workflow template-injection
  path while preserving fail-closed changed-line coverage.
- Pinned the hosted Go toolchain and Vale prose checker to exact releases.
- Initialized the enhanced JAX adapter through its base backend so native
  implementation state and capability metadata are always present.
- Removed a redundant local JSON import from notebook generation.
- Migrated the raw-dictionary EVPPI compatibility bridge to the normative v1
  `FutureWarning` and stable diagnostic-code contract, with an explicit 0.x
  migration and rollback guide.
- Replaced the legacy Python/Docker release checklist with the fail-closed v1
  Maturin, Astro, signed-tag, TestPyPI-to-PyPI, SBOM, provenance, and retained
  registry workflow.
- Aligned Conductor governance with the enforced 90% coverage threshold,
  canonical `changelog.md` path, and Rust result-envelope binding contract.
- Corrected the R binding's GitHub installation links to the canonical
  `edithatogo/voiage` repository and its `r-package/voiageR` subdirectory.
- Corrected the live registry audit so the internal `publish = false` Rust
  workspace is not misreported as an automated crates.io publication.
- Made the R package testable as a clean installed artifact by packaging the
  canonical EVPI oracle, isolating reticulate environment calls behind private
  seams, and rejecting R release tags whose version differs from DESCRIPTION.
- Completed changed-line coverage for native runtime error translation,
  malformed regression envelopes, experimental namespace failures, ENBS
  fail-closed behavior, and discounted structural EVPPI scaling.
- Made Rust provenance and payload digest encoding compatible with the `sha2`
  0.11 digest representation, preserving deterministic lowercase hexadecimal
  hashes during the dependency upgrade.
- Prevented the TestPyPI and PyPI upload steps from attempting to create
  duplicate release attestations in the shared build directory.
- Added a manual release-workflow trigger for safely retrying an existing tag
  when a hosted publication step fails after artifact creation.
- Moved the blocking code-scanning gate into a separate least-privilege job so
  OpenSSF can verify and publish Scorecard results without rejecting the custom
  policy step in its privileged analysis job.
- Removed tracked generated artifacts from version control, including pytest
  temp output, coverage reports, macOS metadata, legacy egg-info files, and R
  CMD check output, and added repo-local ignore rules for those generated
  paths.
- Removed tracked backup files and added repo-local ignore/test coverage so
  editor or one-off `.bak` snapshots do not re-enter version control.
- Removed root-level legacy `test_*.py` scratch files and `test_results_*`
  logs so the maintained test suite is anchored under `tests/`.
- Removed stale root-level completion and coverage reports, obsolete local-path
  mutation/demo scripts, and generated result outputs that duplicated the
  canonical roadmap, changelog, docs, and maintained test suite.
- Removed generated `*.nbconvert.ipynb` notebooks and converted remaining
  `file:///Users/.../voiage` documentation links to portable repository paths.
- Reconciled roadmap status labels so completed spec, polyglot, ecosystem,
  frontier, and Rust-core foundation phases no longer appear as planned while
  external registry, hardware, and speedup evidence gates remain explicit.
- Removed stale Qoder, repository-map, and legacy roadmap mirror documents that
  duplicated the canonical roadmap/todo files and described outdated placeholder
  or v0.1-era state.
- Removed remaining root-level Qoder quest files plus duplicate planning,
  branch-architecture, CLI-changelog, repository-structure, and outdated todo
  mirrors so project state stays anchored in `roadmap.md`, `todo.md`, and
  `changelog.md`.
- Removed legacy root JAX audit/setup, coverage-analysis, benchmark,
  verification, review, and testing-approach scaffolding that was not wired
  into the maintained package, docs, tox, or CI surfaces.
- Fixed the Taskipy `profile` command to point at the tracked profiling script
  and updated that script to use the current public `ValueArray` and
  `ParameterSet` APIs.
- Removed root-level generated CLI sample CSVs and pointed the README and CLI
  example script at the maintained `examples/cli_samples/` fixtures.
- Added the XML parser used by the ecosystem integration module to the base
  runtime dependencies and made the CLI example fail fast on command failures.
- Rewrote the stale root product, technology stack, workflow, and product
  guideline mirrors so they match the current roadmap, AGENTS workflow,
  Sphinx/Starlight documentation boundary, and >90% coverage gate.
- Fixed Sphinx formatting in the HPC developer-guide pages so the docs gate
  passes with warnings treated as errors.
- Replaced the sequential CLI's empty step stub with a pass-through progression model and covered it with focused CLI regression tests.
- Restored the E2E CLI job to install the test runner dependencies it needs
  and converted the remaining comprehensive CLI help checks to the in-process
  Typer runner so the matrix stays stable across Python versions.
- Restored the GitHub Actions tool split so the CI jobs that invoke `tox`,
  `ruff`, `bandit`, and `vulture` install the dev toolset they need, and
  cleaned up the strategy orchestration guide table so the docs site builds
  without warnings.
- Regenerated the Rust core `Cargo.lock` so the benchmark workflow can run the scalar baseline with `--locked` again.
- Switched the adaptive EVSI help assertion to the in-process Typer runner so the CLI help test stays stable across Python versions in CI.
- Cleaned up the frontier family README wording so the experimental contracts now use current fixture-backed status language instead of stale "planned" phrasing.

- Added strategy Conductor tracks for SOTA packaging/review readiness, HPC
  distribution and acceleration, Rust-core ABI and migration policy, and
  polyglot repo/docs architecture.
- Extended the roadmap with a SOTA HPC and community-review program, plus
  current-state and future-state mermaid architecture diagrams.
- Reflected the current docs/release state in the conductor setup, including
  community-review targets, HPC distribution tooling, and optional ABI
  tooling.
- Split the CI and test dependency slices so linting, e2e, coverage, and prose
  checks each run with the tools they actually need, then added unit coverage
  for the new validation and threshold CLI error paths so the repository-wide
  coverage gate stays above 90%.
- Disabled coverage enforcement for benchmark-only runs so the benchmark
  workflow and task alias exercise the benchmark suite without tripping the
  repository-wide coverage gate.
- Archived the Starlight documentation-platform track after recording the
  versioning policy, plugin baseline, migration boundary, and future
  validation gates in the conductor setup.
- Aligned the validation and threshold frontier docs, schemas, examples, and
  runtime maturity labels so the contract surface now consistently reports
  fixture-backed status across the user guide, specs, and runtime output.
- Refreshed the Conductor product, tech-stack, and roadmap setup docs so they
  reflect the Rust-core direction, the current language matrix, and the
  updated project date.
- Added a Starlight documentation-platform track and recorded the initial
  versioning and plugin baseline in the roadmap and conductor setup.

- Archived the Rust EVSI stochastic-kernel follow-on track after landing the
  seeded bootstrap kernel, the fixture-backed parity checks, and the benchmark
  baseline.
- Clarified that the Rust EVSI stochastic-kernel follow-on track is kernel-only
  and that the EVSI summary envelope already lives in the Rust core contract.
- Added a new Conductor track for the Rust EVSI stochastic-kernel follow-on,
  keeping the already-owned EVSI summary contract separate from the future
  kernel implementation.
- Archived the Rust-core numerics engine track after making the EVSI summary
  boundary explicit and documenting that the stochastic kernel remains a
  future follow-on decision outside the current Rust core surface.
- Archived the Rust-core performance and profiling track after documenting the
  handoff, parallelism, and accelerator feasibility boundaries, and updated
  the Conductor registry to point at the archive.
- Added Rust-core developer guidance for the handoff boundary, Rayon/SIMD
  parallelism policy, and GPU/TPU/custom-circuit feasibility limits, with
  links from the developer guide index and the Rust binding README.
- Added a deterministic Rust EVPPI summary envelope in the `voiage-core` crate, alongside a full round-trip test for the new partial-information contract.
- Closed the Rust profiling memory/throughput measurement checkpoint and reconciled the numerics plan around the new EVSI summary contract boundary.
- Added a deterministic Rust EVSI summary envelope and expanded the Rust profiling baseline with a machine-readable memory/throughput artifact plus CI upload for the scalar benchmark.
- Archived the completed Rust-core migration foundation, domain model, bindings/release, and SOTA VOI frontier tracks after the latest review and implementation slices landed, and reconciled the Conductor registry to the archived paths.
- Advanced the Rust-core migration with the migration foundation handoff, the Rust domain-model API boundary, deterministic summary methods in `voiage-core`, a scalar CPU benchmark baseline, and the new preference heterogeneity surface in the Python API.
- Added the first Rust-core migration slices in the `voiage-core` crate, including the domain model, deterministic EVPI/ENBS kernels, and a scalar CPU benchmark baseline, then aligned the migration, binding, and release docs with that core-first shape.
- Added a repo-level smoke layer for the polyglot binding walkthrough READMEs, linked the tutorial entry points from the top-level docs and release guidance, and archived the completed R manual/vignette and polyglot tutorial-surface tracks.
- Added the R package narrative vignette and a deterministic PDF manual build helper, then documented the non-interactive build and verification path in the release and contributor guidance.
- Reworded the roadmap, backlog, README, and polyglot release docs so the R manual/vignette track and the polyglot tutorial surface track now reflect the current doc state: package help pages, the vignette, and the manual build path are in place, while verification and non-Python walkthrough alignment remain tracked work.
- Re-scoped the roadmap and backlog so the Rust-core migration is explicit about a Rust execution core, Python façade, thin bindings/adapters, and scalar-first profiling, and aligned the release docs with that ownership model.
- Reworked the R package's Python-module cache to use a private environment and normalized EVSI prior-sample forwarding, which removed the remaining `R CMD check` warning path and let `r-package/voiageR` pass the full build-and-check flow cleanly.
- Tightened the R binding metadata and namespace, and updated the package tests so `r-package/voiageR` now passes `R CMD build` and `R CMD check --no-manual`.
- Clarified the R package's current release channel and caveats in the polyglot publishing docs so the public guidance now distinguishes GitHub Releases from the external CRAN and r-universe registry flows.
- Archived the remaining completed Conductor tracks for the first external bindings release matrix, dynamic real-options VOI, adjacent frontier extensions, and the lifecourse integration contract so the active registry now only shows live work.
- Closed out the remaining documentation and CLI integration bookkeeping by archiving the docs-developer-experience and cli-integration-testing tracks after the docs, notebook, benchmark, and branch-coverage work landed.
- Refreshed the README with the current feature matrix, a working quick-start, comparison table, documentation links, and help/value sections so the landing page matches the implemented surface.
- Restored the repository verification gate by fixing the remaining style issues in the regression tests and getting the full `ruff`, `ty`, and `pytest --cov=voiage --cov-fail-under=90` suite back to green.
- Closed the remaining docs-developer-experience onboarding checklist items and the CLI completeness bookkeeping after the backend-consistency and command-surface coverage landed.
- Added an executed advanced methods tutorial notebook covering structural VOI,
  NMA VOI, adaptive trial VOI, portfolio VOI, sequential VOI, efficient EVSI,
  CEAF, and extended dominance.
- Wired the benchmark regression checks into the main CI workflow so the committed core metrics regression suite now runs on every push and pull request.
- Archived the completed numerics diagnostics and extension-model track after adding the extension-evolution contract, and removed duplicate live track entries for the already-complete cross-language and ecosystem bookkeeping.
- Marked the Python cleanup phase for public imports, result payload shapes,
  and diagnostic behavior as complete after confirming the curated package
  exports and compatibility warning paths already match the stable contract.
- Added a deprecation warning to the lower-level EVPPI wrapper when raw dict
  parameter samples are passed, and documented the `ParameterSet` path as the
  stable contract-facing form.
- Added a developer-guide page documenting the polyglot tooling split, release versioning contract, and logging policy for contributors and maintainers.
- Aligned the Python release metadata and conda update path so the feedstock
  recipe uses the PyPI sdist hash, the changelog filename matches the on-disk
  file, and the release docs describe the live automation accurately.
- Restored the CI and tox lint path for Bandit by adding it to the dev tool
  set and wiring the security check into the local lint env, and committed the
  Vale configuration files that the prose job expects at the repository root.
- Relaxed two CLI test assertions so they accept the rich help and error
  rendering used by Typer across local and CI environments.
- Fixed the coverage-report workflow by installing tox through the locked dev
  environment and relaxed the main CLI help assertion so it no longer depends
  on a specific rich-rendered option line in GitHub Actions.
- Marked the CLI E2E suite as `e2e` in pytest collection and removed the
  coverage gate from the integration and E2E CI jobs so those jobs exercise
  their own scope instead of failing on the global unit-test threshold.
- Split the coverage gate into its own CI job so the unit matrix can collect
  coverage for Codecov without enforcing the repo-wide threshold twice.

## [0.2.0] - 2025-08-02

### Changed
- **Major Refactoring of Core API and Data Structures**:
  - Introduced a new object-oriented interface (`voiage.analysis.DecisionAnalysis`) as the primary entry point for VOI calculations (EVPI, EVPPI). This encapsulates the state of a decision problem.
  - Implemented a new computational backend system (`voiage.backends`) with NumPy as the default backend. This will allow for future extensions to support other backends like JAX or PyTorch.
  - Centralized and standardized all core data structures (e.g., `ValueArray`, `ParameterSet`, `TrialDesign`) in `voiage.schema.py`.
  - Provided backward-compatible wrappers and aliases in `voiage.core.data_structures` to ensure that existing code continues to work.
  - The functional API in `voiage.methods.basic` now uses the new `DecisionAnalysis` class, providing a consistent implementation.

## [0.1.0]

### Fixed
- Fixed GitHub Pages deployment workflow by adding required permissions (`pages: write`, `id-token: write`) and environment configuration. Removed deprecated `github_token` parameter from `deploy-pages@v4` action.

### Added
- Initial project structure and placeholder files.
- Core dependencies in `pyproject.toml`.
- Pre-commit hooks for `black`, `flake8`, and `ty`.
- `NetBenefitArray`, `PSASample`, `TrialArm`, `TrialDesign`, `PortfolioStudy`, `PortfolioSpec`, and `DynamicSpec` data structures.
- `evpi()`, `evppi()`, `evsi()`, and `enbs()` methods.
- Unit tests for `evpi()`, `evppi()`, `evsi()`, and `enbs()`.
- Initial documentation in the `docs/` directory.
- Synchronized the core API README indexes with the current schema, example, fixture, and validator layout.
- Added regression coverage for callable import resolution and schema round-trips.

### Changed
- Updated dependency management with pip-tools
- Improved code coverage reporting with Codecov
- Enhanced CI/CD pipeline with additional checks

### Fixed
- Hardened the Rust benchmark baselines so they no longer depend on timing assertions, versioned the Rust core `Cargo.lock` so locked CI builds work reliably, split the CI test stack into a lighter `ci` extra to avoid disk exhaustion, and improved the benchmark workflow to print captured Cargo output when a baseline fails in CI.
* Add a fixture-backed causal-identification and transportability VOI runtime.
### Added

- Added fixture-backed capacity- and budget-constrained VOI with runtime,
  diagnostics, CLI, frontier fixtures, and Astro documentation.
- Added fixture-backed federated and privacy-preserving VOI with secure
  summary aggregation, privacy-budget diagnostics, CLI, frontier fixtures,
  and Astro documentation.
- Added fixture-backed AI-assisted evidence-triage VOI with human-in-the-loop
  audit, reviewer-time, extraction-error, model-drift, and decision-impact
  diagnostics, plus CLI, frontier fixtures, and Astro documentation.
- Added fixture-backed explainability and transparency VOI with adoption, trust, governance, audit-cost, CLI, Astro documentation, and frontier-contract diagnostics.
- Added fixture-backed interoperability and standardization VOI with harmonization, evidence reuse, transformation-error, CLI, Astro documentation, and frontier-contract diagnostics.
- Added fixture-backed regulatory and market-access VOI with approval, reimbursement, label, pricing, coverage, delay-cost, CLI, Astro documentation, and frontier-contract diagnostics.
- Added fixture-backed replication and reproducibility VOI with replication, audit, reanalysis, credibility, CLI, Astro documentation, and frontier-contract diagnostics.
- Added fixture-backed evidence obsolescence and refresh VOI with evidence age, drift, cadence, living-review, model-refresh, CLI, Astro documentation, and frontier-contract diagnostics.
- Added fixture-backed strategic behavior and game-theoretic VOI with equilibrium, incentive, disclosure, bargaining, regret, adversarial, CLI, Astro documentation, and frontier-contract diagnostics.
- Added unified accelerator evidence packet validation and deterministic indexing for passed GPU and blocked TPU/Metal runs, preserving CPU fallback and external-gate reasons.
## Unreleased

- Added an explicit `--source-root` policy control to every standardized
  ingestion CLI command, allowing descriptor and verified local resource roots
  to be selected independently without weakening fail-closed size, cache, or
  offline policy enforcement.

- Submitted the signed v2.0.0 Rust C ABI to BinaryBuilder through Yggdrasil,
  added the Julia package licence and Aqua checks, removed runtime-only test
  dependencies and the committed library manifest, expanded Julia CI across
  Julia 1.10--1.12 on Linux, macOS, and Windows, and made TagBot
  subpackage-aware with repository-scoped deploy-key authentication for the
  future General registration.
- Selected direct JOSS review for the Rust-centred polyglot package, recorded
  the rechecked pending arXiv status, and added a non-author clean-install and
  research-use protocol without treating automated agents as community
  adoption.
- Fixed source-distribution reproducibility by embedding the committed source
  identity before isolated builds, and repaired invalid exception syntax and
  type-only backend annotations in the assurance branch.
- Keep the reproducible release SBOM as the workflow-owned CycloneDX artifact;
  disable Maturin's path-bearing per-wheel Cargo SBOM.

- Added a reproducible Conda-Forge feedstock handoff recording release,
  workflow, recipe, credential, maintainer-merge, and package-index evidence.
- Archived the Conda-Forge follow-through track with feedstock merge and channel
  indexing retained as explicit external gates.
- Added R CRAN/r-universe readiness evidence with reproducible package build,
  CRAN-style check, PDF manual, and explicit manual submission/indexing gates.
- Added Julia General readiness evidence with passing `Pkg.test()`, Compat and
  TagBot/release workflow verification, and explicit registration/approval gates.
- Added a draft Spack recipe and blocked upstream-PR handoff with reproducible
  source-tag, syntax, concretization, and package-visibility evidence.
- Archived the Julia registry follow-through track with General registration
  and maintainer approval retained as external gates.
- Archived the R registry follow-through track with CRAN review and r-universe
  indexing retained as external gates.
- Archived the Spack package follow-through track with the reproducible draft
  recipe retained and upstream review, merge, and package visibility explicit.
- Added a checksum-pinned EasyBuild easyconfig draft with local syntax and
  upstream visibility evidence; maintainer review, merge, and toolchain-backed
  dry-run/build remain explicit external gates.
- Archived the EasyBuild follow-through track with the validated easyconfig and
  its upstream review, merge, and visibility gates retained.
- Added an E4S inclusion packet linking the reproducible release, license, and
  archived HPC packaging evidence while preserving E4S curation and package
  stack verification as external gates.
- Archived the E4S follow-through track with curation, stack verification, and
  prerequisite upstream package gates retained as external.
- Added an HPSF curation packet with current governance, security, release, CI,
  and public-surface evidence while preserving submission and review as
  external gates.
- Added an FPGA runtime handoff linking reproducible pre-silicon evidence and
  the explicit no-board CPU-fallback boundary; board runtime remains external.
- Archived the FPGA runtime follow-through track with physical board and
  bitstream evidence retained as explicit external gates.
- Added an ASIC MPW/silicon handoff linking reproducible RTL and pre-silicon
  evidence while preserving shuttle, fabrication, bring-up, and silicon
  runtime as external gates.
- Archived the ASIC MPW/silicon follow-through track with shuttle, fabrication,
  bring-up, and runtime evidence retained as external gates.
- Recorded a no-go decision for production FPGA/ASIC acceleration until direct
  board/silicon runtime, parity, throughput, cost, maintenance, and review
  evidence is available.
- Archived the custom-circuit production review with the no-go boundary and
  CPU-authoritative fallback retained for future external evidence.
- Archived the HPSF curation follow-through track with portal submission,
  curation review, approval, and listing retained as external gates.

- Added a machine-readable TPU production-scale evidence contract with CPU
  fallback, EVPI parity, compile/transfer overhead, deterministic indexing, and
  an explicit Colab/gcloud availability gate.
- Added a 13-channel external registry publication evidence manifest and
  validator that separates in-repo readiness from publication, indexing,
  approval, credentials, and maintainer gates.
- Completed the repository-owned TPU production evidence track while retaining
  authenticated Colab/gcloud allocation and reviewed speedup as external gates.
- Completed the repository-owned external registry publication evidence track;
  live publication, indexing, credentials, and maintainer approval remain
  explicitly external per channel.
