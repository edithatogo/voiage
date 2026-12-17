"""Bind the reviewed Pyphen license choice to its version and tool manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
PYPHEN_VERSION = "0.19.0"
PYPHEN_PURL = f"pkg:pypi/pyphen@{PYPHEN_VERSION}"
PYPHEN_LICENSE = "GPL-2.0-or-later OR LGPL-2.1-or-later OR MPL-1.1"
MANIFESTS = frozenset({"requirements-arxiv.txt", "requirements-joss.txt"})


def matches_pyphen_exclusion(purl: str) -> bool:
    """Match the pinned action's decoded namespace/name exclusion identity."""
    parts = purl.split("/")
    if len(parts) < 2 or parts[0].casefold() != "pkg:pypi":
        return False
    namespace = unquote(parts[1]) if len(parts) > 2 else None
    remainder = "/".join(parts[2:]) if len(parts) > 2 else parts[1]
    match = re.match(r"([^@#?]+)", remainder)
    name = unquote(match[1]) if match else None
    full_name = f"{namespace}/{name}" if namespace and name else name or namespace
    return full_name is not None and full_name.casefold() == "pyphen"


def validate_pins(root: Path) -> None:
    """Require the two current review environments to retain the reviewed pin."""
    for manifest in sorted(MANIFESTS):
        pins = [
            line.strip()
            for line in (root / manifest).read_text(encoding="utf-8").splitlines()
            if re.match(
                r"^pyphen(?:\s|[=<>!~;\[]|$)", line.strip(), flags=re.IGNORECASE
            )
        ]
        if pins != [f"pyphen=={PYPHEN_VERSION}"]:
            raise ValueError(f"{manifest}: Pyphen requires a new license review")


def validate_changes(changes: object) -> int:
    """Reject any added Pyphen dependency outside the documented license choice."""
    if not isinstance(changes, list):
        raise TypeError("dependency review response must be a JSON array")
    reviewed = 0
    for change in changes:
        if not isinstance(change, dict) or change.get("change_type") not in {
            "added",
            "removed",
        }:
            raise ValueError("invalid dependency review change")
        if change["change_type"] == "removed":
            continue
        purl = change.get("package_url")
        if not isinstance(purl, str):
            raise TypeError("dependency review change has no package URL")
        # The pinned action ignores versions when matching license exclusions.
        # Normalize names here to cover every Pyphen PURL that it can exclude.
        if not matches_pyphen_exclusion(purl):
            continue
        expected = {
            "package_url": PYPHEN_PURL,
            "version": PYPHEN_VERSION,
            "license": PYPHEN_LICENSE,
        }
        if any(change.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Pyphen version or license differs from the reviewed grant"
            )
        if change.get("manifest") not in MANIFESTS:
            raise ValueError("Pyphen license choice is limited to the review tools")
        reviewed += 1
    return reviewed


def validate_pages(pages: object) -> int:
    """Validate every page collected by gh api --paginate --slurp."""
    if not isinstance(pages, list):
        raise TypeError("dependency review pages must be a JSON array")
    if not pages:
        raise ValueError("dependency review response contains no pages")
    return sum(validate_changes(page) for page in pages)


def main(argv: list[str] | None = None) -> int:
    """Validate the actual GitHub dependency diff before its license exclusion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependency-changes", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        validate_pins(ROOT)
        pages = json.loads(args.dependency_changes.read_text(encoding="utf-8"))
        count = validate_pages(pages)
    except (OSError, TypeError, ValueError) as exc:
        print(f"Review-tool license gate failed: {exc}", file=sys.stderr)
        return 1
    print(f"Reviewed Pyphen MPL-1.1 choice: {count} added dependency entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
