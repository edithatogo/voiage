"""Regression checks for the bounded optional-tool license disposition."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "review_only_licenses", ROOT / "scripts/check_review_only_licenses.py"
)
assert SPEC is not None
assert SPEC.loader is not None
POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY)


def pyphen_change(**overrides: Any) -> dict[str, Any]:
    """Return a GitHub dependency-review response entry for the reviewed input."""
    change = {
        "change_type": "added",
        "manifest": "requirements-arxiv.txt",
        "ecosystem": "pip",
        "name": "pyphen",
        "version": "0.19.0",
        "package_url": "pkg:pypi/pyphen@0.19.0",
        "license": "GPL-2.0-or-later OR LGPL-2.1-or-later OR MPL-1.1",
    }
    change.update(overrides)
    return change


def test_reviewed_current_pins_and_both_manifests_are_accepted() -> None:
    POLICY.validate_pins(ROOT)
    assert (
        POLICY.validate_changes(
            [pyphen_change(), pyphen_change(manifest="requirements-joss.txt")]
        )
        == 2
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"version": "0.20.0"},
        {"package_url": "pkg:pypi/pyphen@0.20.0"},
        {"package_url": "pkg:pypi/pyphen"},
        {"package_url": "pkg:pypi/Pyphen@0.20.0"},
        {"package_url": "pkg:pypi/%70yphen@0.20.0"},
        {"package_url": "pkg:pypi//pyphen@0.20.0"},
        {"package_url": "pkg:pypi/pyphen/@0.20.0"},
        {"license": "GPL-2.0-or-later"},
        {"license": None},
        {"manifest": "pyproject.toml"},
        {"manifest": "uv.lock"},
    ],
)
def test_other_versions_licenses_or_manifests_require_review(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        POLICY.validate_changes([pyphen_change(**overrides)])


@pytest.mark.parametrize("response", [{"message": "Not Found"}, None, [None], [{}]])
def test_invalid_api_responses_fail_closed(response: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        POLICY.validate_changes(response)


def test_removals_and_other_packages_remain_for_standard_dependency_review() -> None:
    assert (
        POLICY.validate_changes(
            [
                pyphen_change(change_type="removed", version="0.18.1"),
                pyphen_change(name="other", package_url="pkg:pypi/other@1.0"),
            ]
        )
        == 0
    )


def test_future_tool_pin_requires_a_new_license_review(tmp_path: Path) -> None:
    for filename in POLICY.MANIFESTS:
        (tmp_path / filename).write_text("pyphen==0.20.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires a new license review"):
        POLICY.validate_pins(tmp_path)


def test_all_dependency_pages_are_checked() -> None:
    assert (
        POLICY.validate_pages(
            [[pyphen_change()], [pyphen_change(manifest="requirements-joss.txt")]]
        )
        == 2
    )
    assert POLICY.validate_pages([[]]) == 0


def test_unreviewed_pyphen_on_a_later_page_is_rejected() -> None:
    first_page = [pyphen_change(name="other", package_url="pkg:pypi/other@1.0")]
    later_page = [pyphen_change(version="0.20.0")]
    with pytest.raises(ValueError, match="differs from the reviewed grant"):
        POLICY.validate_pages([first_page, later_page])


@pytest.mark.parametrize("pages", [[], None, [[pyphen_change()], {"message": "error"}]])
def test_missing_or_malformed_pages_fail_closed(pages: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        POLICY.validate_pages(pages)


def test_live_diff_guard_precedes_the_narrow_license_exclusion() -> None:
    workflow = (ROOT / ".github/workflows/dependency-review.yml").read_text()
    assert workflow.index("check_review_only_licenses.py") < workflow.index(
        "uses: actions/dependency-review-action@"
    )
    assert "dependency-graph/compare/" in workflow
    assert "gh api --paginate --slurp" in workflow
    assert "github.event.pull_request.head.sha" in workflow
    assert "github.event.merge_group.head_sha" in workflow
    assert "allow-dependencies-licenses: pkg:pypi/pyphen@0.19.0" in workflow
    assert "license-check: true" in workflow
    assert "vulnerability-check: true" in workflow
    assert "fail-on-severity: moderate" in workflow
    assert "deny-licenses: GPL-2.0, GPL-3.0, AGPL-1.0, AGPL-3.0" in workflow
    assert "continue-on-error" not in workflow
