"""Resource-limit parsing through all three ingestion command boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

from click import unstyle
import pytest
from typer import rich_utils
from typer.testing import CliRunner

from voiage.ingestion import cli
from voiage.ingestion.base import IngestionError, SourceAccessPolicy, SourceSelection

if TYPE_CHECKING:
    from pathlib import Path

_COMMANDS = ("validate", "normalize", "calculate-from-dataset")
_OPTIONS = ("--max-resource-bytes", "--max-resource-rows")
_DEFAULT_BYTES = 512 * 1024 * 1024
_DEFAULT_ROWS = 10_000_000


@pytest.fixture(params=[False, True], ids=["ambient", "forced-style"])
def force_styled_output(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> bool:
    """Exercise real Rich ANSI output as well as the ambient terminal mode."""
    enabled = bool(request.param)
    if enabled:
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setenv("FORCE_COLOR", "1")
        # Typer captures the force-terminal environment at import time.
        monkeypatch.setattr(rich_utils, "FORCE_TERMINAL", True)
    return enabled


@pytest.fixture
def captured_policies(monkeypatch: pytest.MonkeyPatch) -> list[SourceAccessPolicy]:
    """Observe the policy after real CLI parsing, before resource access."""
    policies: list[SourceAccessPolicy] = []

    def capture(
        _descriptor: Path,
        *,
        policy: SourceAccessPolicy,
        expected_provider: str | None,
        selection: SourceSelection | None,
    ) -> NoReturn:
        assert expected_provider is None
        assert selection is None
        policies.append(policy)
        raise IngestionError("resource-limit policy reached")

    monkeypatch.setattr(cli, "_ingest_bundle", capture)
    return policies


def _arguments(command: str, tmp_path: Path) -> list[str]:
    descriptor = tmp_path / "descriptor.json"
    descriptor.write_text("{}", encoding="utf-8")
    arguments = [command, str(descriptor)]
    if command == "normalize":
        arguments.extend(["--output", str(tmp_path / "output.arrow")])
    return arguments


@pytest.mark.parametrize("command", _COMMANDS)
def test_resource_limit_defaults_reach_the_ingestion_policy(
    command: str,
    tmp_path: Path,
    captured_policies: list[SourceAccessPolicy],
) -> None:
    result = CliRunner().invoke(cli.app, _arguments(command, tmp_path))

    assert result.exit_code == 3, result.output
    assert "resource-limit policy reached" in result.output
    assert len(captured_policies) == 1
    policy = captured_policies[0]
    assert policy.max_resource_bytes == _DEFAULT_BYTES
    assert policy.max_resource_rows == _DEFAULT_ROWS
    assert isinstance(policy.max_resource_bytes, int)
    assert isinstance(policy.max_resource_rows, int)


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize("option", _OPTIONS)
@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("1", 1),
        ("+12", 12),
        ("0007", 7),
        (" 9 ", 9),
        ("1_024", 1024),
        ("9223372036854775808", 1 << 63),
    ],
)
def test_positive_resource_limits_retain_integer_parsing(
    command: str,
    option: str,
    raw_value: str,
    expected: int,
    tmp_path: Path,
    captured_policies: list[SourceAccessPolicy],
) -> None:
    arguments = [*_arguments(command, tmp_path), option, raw_value]
    result = CliRunner().invoke(cli.app, arguments)

    assert result.exit_code == 3, result.output
    assert "resource-limit policy reached" in result.output
    assert len(captured_policies) == 1
    policy = captured_policies[0]
    assert policy.max_resource_bytes == (
        expected if option == "--max-resource-bytes" else _DEFAULT_BYTES
    )
    assert policy.max_resource_rows == (
        expected if option == "--max-resource-rows" else _DEFAULT_ROWS
    )
    assert isinstance(policy.max_resource_bytes, int)
    assert isinstance(policy.max_resource_rows, int)


@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize("option", _OPTIONS)
@pytest.mark.parametrize("raw_value", ["0", "-1", "-999", "1.5", "1e3", "invalid", ""])
def test_invalid_resource_limits_refuse_before_ingestion(
    command: str,
    option: str,
    raw_value: str,
    tmp_path: Path,
    captured_policies: list[SourceAccessPolicy],
    force_styled_output: bool,
) -> None:
    arguments = [*_arguments(command, tmp_path), option, raw_value]
    result = CliRunner().invoke(cli.app, arguments, color=force_styled_output)
    output = unstyle(result.output)

    assert result.exit_code == 2, output
    assert "Invalid value" in output
    assert option in output
    if force_styled_output:
        assert "\x1b[" in result.output
    assert captured_policies == []
    assert not (tmp_path / "output.arrow").exists()


@pytest.mark.parametrize("command", _COMMANDS)
def test_resource_limit_help_does_not_access_resources(
    command: str,
    captured_policies: list[SourceAccessPolicy],
    force_styled_output: bool,
) -> None:
    result = CliRunner().invoke(cli.app, [command, "--help"], color=force_styled_output)
    output = unstyle(result.output)

    assert result.exit_code == 0, output
    assert "--max-resource-bytes" in output
    assert "--max-resource-rows" in output
    if force_styled_output:
        assert "\x1b[" in result.output
    assert captured_policies == []
