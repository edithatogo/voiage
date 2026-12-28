"""Regression tests for exact-source checkout provenance in C15 gates."""

from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
MEASUREMENTS = (
    ROOT
    / "conductor"
    / "tracks"
    / "agent_safe_engineering_20260907"
    / "ci-measurements.json"
)
SOURCE_HEAD_EXPRESSION = "${{ github.event.pull_request.head.sha || github.sha }}"


def _assert_exact_head_steps(steps: list[dict[str, object]]) -> None:
    checkout = steps[0]
    assert str(checkout["uses"]).startswith("actions/checkout@")
    options = checkout["with"]
    assert isinstance(options, dict)
    assert options == {
        "ref": SOURCE_HEAD_EXPRESSION,
        "fetch-depth": 0,
        "persist-credentials": False,
    }

    assertion = steps[1]
    assert assertion["name"] == "Assert and record exact source head"
    assert assertion["env"] == {"EXPECTED_SOURCE_HEAD": SOURCE_HEAD_EXPRESSION}
    command = str(assertion["run"])
    assert 'tested_head="$(git rev-parse HEAD)"' in command
    assert 'test "${tested_head}" = "${EXPECTED_SOURCE_HEAD}"' in command
    assert "GITHUB_STEP_SUMMARY" in command


def test_every_polyglot_job_binds_and_records_exact_source_head() -> None:
    workflow = yaml.safe_load(
        (WORKFLOWS / "bindings-ci.yml").read_text(encoding="utf-8")
    )
    for job_name in ("rust", "julia", "r"):
        _assert_exact_head_steps(workflow["jobs"][job_name]["steps"])


def test_mutation_job_binds_and_records_exact_source_head() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    _assert_exact_head_steps(workflow["jobs"]["test-mutation"]["steps"])


def test_coverage_job_binds_and_records_exact_source_head() -> None:
    workflow = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    _assert_exact_head_steps(workflow["jobs"]["coverage-report"]["steps"])


def test_ci_measurements_bind_reproducibility_inputs() -> None:
    """Cost observations cannot be reused across incompatible execution inputs."""
    measurements = yaml.safe_load(MEASUREMENTS.read_text(encoding="utf-8"))
    assert measurements["schema_version"] == "1.0"
    assert measurements["required_identity"] == [
        "source_head",
        "lock_digest",
        "interpreter",
        "coverage_config_digest",
        "feature_configuration",
    ]
    assert measurements["failure_policy"] == {
        "failed_subprocess": "failed",
        "cancelled_shard": "failed",
        "missing_coverage_artifact": "failed",
        "retry": "retain_first_failure_and_mark_flaky",
    }
    assert measurements["observations"]
    for observation in measurements["observations"]:
        assert set(observation) >= {
            "lane",
            "source_head",
            "lock_digest",
            "interpreter",
            "coverage_config_digest",
            "feature_configuration",
            "cold_seconds",
            "warm_seconds",
            "tests_passed",
            "status",
        }
        assert observation["status"] in {"observed", "pending"}


def test_local_maintenance_pins_one_revision_and_defaults_to_preview() -> None:
    """Keep manual proposals on the public owner branch and one tools revision."""
    path = WORKFLOWS / "local-agent-maintenance.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    triggers = config[True]  # PyYAML reads the unquoted on key as a boolean.
    assert list(triggers) == ["workflow_dispatch"]
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert inputs["dry_run"]["default"] is True
    assert inputs["allow_write_branch"]["default"] is False
    job = config["jobs"]["maintain"]
    assert "github.actor_id == github.repository_owner_id" in job["if"]
    assert "github.event.repository.private == false" in job["if"]
    assert "github.event.repository.default_branch" in job["if"]
    options = job["with"]
    assert job["uses"] == (
        "edithatogo/repository-standards/.github/workflows/"
        f"local-agent-maintenance.yml@{options['standards_ref']}"
    )
    assert "scripts/repo_harness.py" in options["precheck_command"]
    assert options["dry_run"] == "${{ inputs.dry_run != false }}"
    assert options["allow_write_branch"] == "${{ inputs.allow_write_branch == true }}"
    assert "allow_write_pr" not in options
