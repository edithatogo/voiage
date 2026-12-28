"""Contracts for the fail-closed CI and test optimization design."""

from __future__ import annotations

import configparser
import json
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).parents[1]
DESIGN_PATH = (
    ROOT / "specs" / "submission-readiness" / "ci-optimization-design-20260829.json"
)
BASELINE_PATH = (
    ROOT
    / "specs"
    / "submission-readiness"
    / "test-ci-performance-baseline-20260829.json"
)
PROFILE_PATH = (
    ROOT / "specs" / "submission-readiness" / "scalene-test-profile-20260829.json"
)


def _design() -> dict[str, object]:
    return json.loads(DESIGN_PATH.read_text(encoding="utf-8"))


def test_workflow_classes_keep_full_main_and_release_authority() -> None:
    workflows = _design()["workflow_classes"]

    assert workflows.keys() == {"pull_request", "main", "release", "preview"}
    assert workflows["pull_request"]["target_feedback_minutes"] == 10
    assert workflows["main"]["required"] is True
    assert workflows["release"]["required"] is True
    assert "non-sharded full suite" in workflows["release"]["selection"]
    assert workflows["preview"]["required"] is False
    assert "Never cancel" in workflows["release"]["cancellation"]


def test_python_parallelism_is_bounded_deterministic_and_fail_closed() -> None:
    execution = _design()["python_execution"]
    shards = execution["deterministic_sharding"]

    assert execution["worker_policy"]["candidates"] == [4, 6, 8]
    assert "Unbounded -n auto" in execution["worker_policy"]["prohibited"]
    assert "SHA-256" in shards["algorithm"]
    assert "Python hash()" in shards["forbidden_inputs"]
    assert "fails the fan-in gate" in shards["drift_rule"]
    assert execution["serial_groups"]["initial_membership"]


def test_coverage_and_change_selection_cannot_omit_release_validation() -> None:
    design = _design()
    coverage = design["python_execution"]["coverage"]
    selection = design["change_selection"]

    assert "reject missing inputs" in coverage["merge"]
    assert "fresh non-sharded full coverage gate" in coverage["release"]
    assert selection["role"] == "additive early feedback only"
    assert "selects all stable lanes" in selection["fail_closed"]
    assert "ignore change-based omission" in selection["fail_closed"]


def test_caches_and_reusable_artifacts_preserve_identity_and_evidence() -> None:
    design = _design()
    caches = design["cache_policy"]
    artifact_ids = {artifact["id"] for artifact in design["artifact_dag"]}

    assert artifact_ids == {
        "source-and-lock-identity",
        "python-wheel",
        "native-ffi",
        "documentation-inputs",
        "coverage-fan-in",
    }
    assert {
        "test outcomes",
        "release attestations",
        "Conductor evidence entries",
    } <= set(caches["never_cache"])
    assert "never treat a cache hit as validation" in caches["poisoning_controls"]
    assert all(caches["allowed"].values())


def test_design_covers_all_measured_performance_and_profile_findings() -> None:
    design = _design()
    closure = design["finding_closure"]
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    source_ids = {
        *(finding["id"] for finding in baseline["findings"]),
        *(experiment["id"] for experiment in profile["required_experiments"]),
    }

    assert (
        closure.keys()
        == source_ids
        == {
            "PERF-001",
            "PERF-002",
            "PERF-003",
            "PERF-004",
            "PERF-005",
            "PERF-006",
            "PERF-007",
            "PROF-001",
            "PROF-002",
            "PROF-003",
            "PROF-004",
            "PROF-005",
        }
    )
    assert len(design["required_fan_in"]) >= 7
    assert len(design["implementation_order"]) == 10
    assert "same outcomes" in design["profiling_and_measurement"]["acceptance"]


def test_promoted_python_lanes_use_bounded_workstealing_and_single_ci_coverage() -> (
    None
):
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    operational = (ROOT / ".github/workflows/operational-assurance.yml").read_text(
        encoding="utf-8"
    )
    tox = (ROOT / "tox.ini").read_text(encoding="utf-8")

    assert "--numprocesses=auto" not in ci
    assert "--numprocesses=6" in ci
    assert "--dist=worksteal" in ci
    assert "Run bounded parallel unit compatibility tests" in ci
    assert "tests/test_numerical_reference_cases.py" in ci
    assert "tests/test_python_rust_bridge.py" in ci
    assert ci.count("Upload authoritative coverage to Codecov") == 1
    assert "-n 2 --dist=worksteal" in operational
    assert "-n 2 --dist=worksteal" in tox
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in ci
    assert (
        "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in operational
    )


def test_tox_package_environments_build_checkout_only_once() -> None:
    config = configparser.ConfigParser(interpolation=None)
    config.read(ROOT / "tox.ini", encoding="utf-8")

    default = config["testenv"]
    assert default["package"].strip() == "wheel"
    assert default.get("extras", "").split() == ["jax"]
    assert ".[ci]" not in default.get("deps", "")
    assert {"defusedxml", "pytest", "hypothesis", "rfc8785"} <= {
        dependency.split("<", maxsplit=1)[0].split(">", maxsplit=1)[0].lower()
        for dependency in default["deps"].splitlines()
    }
    for environment in (
        "testenv:ingestion-conformance",
        "testenv:min_versions",
        "testenv:max_versions",
        "testenv:coverage_report",
    ):
        assert ".[ci]" not in config[environment].get("deps", "")
    joss_dependencies = config["testenv:joss"]["deps"].lower()
    assert ".[ci]" not in joss_dependencies
    assert "pytest" in joss_dependencies
    assert "pyyaml" in joss_dependencies
    assert "--noconftest" in config["testenv:joss"]["commands"]
    assert config["testenv:coverage_report"]["extras"].split() == ["ci"]


def test_local_hosted_and_precommit_ty_frontiers_use_the_same_rules() -> None:
    """A ty rule rename must not silently change one gate's policy."""
    config = configparser.ConfigParser(interpolation=None)
    config.read(ROOT / "tox.ini", encoding="utf-8")
    local_command = config["testenv:typecheck"]["commands"]
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    hosted_command = workflow.split("    - name: Run ty frontier", 1)[1].split(
        "    - name:", 1
    )[0]
    local_rules = set(re.findall(r"--ignore\s+([\w-]+)", local_command))
    hosted_rules = set(re.findall(r"--ignore\s+([\w-]+)", hosted_command))
    precommit = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    ty_hook = next(
        hook
        for repo in precommit["repos"]
        if repo["repo"] == "local"
        for hook in repo["hooks"]
        if hook["id"] == "ty"
    )
    # The hook must still type-check source and stubs in mixed commits.
    assert set(ty_hook["types_or"]) == {"python", "pyi"}
    hook_rules = {
        arg.removeprefix("--ignore=")
        for arg in ty_hook["args"]
        if arg.startswith("--ignore=")
    }
    assert local_rules == hosted_rules == hook_rules
    assert {"missing-attribute", "missing-union-attribute"} <= local_rules
    assert "unresolved-attribute" not in local_rules


def test_tox_compatibility_lanes_do_not_repeat_the_full_coverage_suite() -> None:
    config = configparser.ConfigParser(interpolation=None)
    config.read(ROOT / "tox.ini", encoding="utf-8")
    required_contracts = (
        "tests/test_numerical_reference_cases.py",
        "tests/test_core_metrics_regression.py",
        "tests/test_contract_bundle.py",
        "tests/test_v2_stable_api_contract.py",
        "tests/test_version_sync.py",
        "tests/test_dataframe_interchange_sdk.py",
        "tests/test_python_rust_bridge.py",
        "tests/test_cli_expected_utility_information.py",
    )

    default_command = config["testenv"]["commands"]
    for environment in ("testenv", "testenv:min_versions", "testenv:max_versions"):
        command = config[environment].get("commands", default_command)
        assert all(contract in command for contract in required_contracts)
    coverage_command = config["testenv:coverage_report"]["commands"]
    assert "run_installed_pytest.py tests/ -n 2 --dist=worksteal" in coverage_command
    assert "--cov-fail-under=90" in coverage_command


def test_release_retains_fresh_non_sharded_full_validation() -> None:
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    release_gate = workflow.split("  full-release-validation:", 1)[1].split(
        "  wheels:", 1
    )[0]

    assert "Non-sharded full release validation" in release_gate
    assert "uv run --frozen --no-sync pytest tests/" in release_gate
    assert "-n 6" not in release_gate
    assert "needs: [resolve-tag, full-release-validation" in workflow


def test_docs_check_and_build_reuse_the_polyglot_tool_build() -> None:
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    docs_job = ci.split("  docs:", maxsplit=1)[1]
    tox = (ROOT / "tox.ini").read_text(encoding="utf-8")
    tox_docs = tox.split("[testenv:docs]", maxsplit=1)[1].split(
        "[testenv:ingestion-conformance]", maxsplit=1
    )[0]

    assert "pnpm run check" in docs_job
    assert "pnpm exec astro build" in docs_job
    assert "pnpm run check" in tox_docs
    assert "pnpm exec astro build" in tox_docs


def test_binding_caches_are_lock_and_toolchain_keyed() -> None:
    workflow = (ROOT / ".github/workflows/bindings-ci.yml").read_text(encoding="utf-8")

    assert workflow.count("actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9") >= 3
    assert "hashFiles('rust/Cargo.lock')" in workflow
    assert "hashFiles('bindings/julia/Project.toml')" in workflow
    assert "hashFiles('r-package/voiageR/src/rust/Cargo.lock')" in workflow
    assert "${{ matrix.julia }}" in workflow
    assert "${{ matrix.rust_target }}" in workflow
    assert workflow.startswith("name: R CMD Check")


def test_required_pr_checks_run_before_non_required_ci_and_path_filtered_workflows() -> (
    None
):
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs = ci["jobs"]
    stage1_gates = {"repository-harness", "version-sync", "lint"}
    for required_stage2 in (
        "test-unit",
        "coverage-report",
        "benchmark-regression",
        "test-integration",
        "test-e2e",
        "docs",
    ):
        assert stage1_gates <= set(jobs[required_stage2].get("needs", []))

    for non_required_stage3 in (
        "ingestion-conformance",
        next(k for k in jobs if k.endswith("-free-runtime")),
        "excel-interchange",
        "example-smoke",
        "free-threaded-observation",
        "test-mutation",
    ):
        assert "test-unit" in jobs[non_required_stage3].get("needs", [])

    for workflow_name in (
        "c15-cross-platform.yml",
        "operational-assurance.yml",
        "dependency-frontier.yml",
        "community-standards.yml",
        "fair-software.yml",
    ):
        wf = yaml.safe_load(
            (ROOT / ".github/workflows" / workflow_name).read_text(encoding="utf-8")
        )
        triggers = wf.get("on") or wf.get(True)
        assert triggers["pull_request"]["paths"], (
            f"{workflow_name} must path-filter pull_request runs"
        )
        push_cfg = triggers.get("push", {})
        if isinstance(push_cfg, dict):
            assert "paths" not in push_cfg, (
                f"{workflow_name} must remain unconditional on push"
            )
