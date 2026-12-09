"""Empty selective feedback requires unchanged source and cache evidence."""

from pathlib import Path
import subprocess

import pytest

from scripts import test_acceleration as runner


@pytest.mark.parametrize("exit_code", [0, 5])
@pytest.mark.parametrize(
    "change", ["none", "python", "database", "missing-database", "journal"]
)
def test_empty_selection_requires_exact_completed_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int, change: str
) -> None:
    root = tmp_path
    (root / "tests").mkdir()
    source = root / "tests/test_a.py"
    source.write_text("def test_a(): pass\n")
    cache = root / "cache"
    cache.mkdir()
    database = cache / "testmon"
    monkeypatch.setattr(runner.importlib.metadata, "distributions", lambda: [])
    monkeypatch.setattr(
        runner.subprocess, "check_output", lambda *a, **kw: "tests/test_a.py"
    )
    calls = 0

    def execute(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        junit = Path(command[command.index("--junitxml") + 1])
        if calls == 1:
            database.write_bytes(b"synthetic database")
            junit.write_text(
                '<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0"/></testsuites>'
            )
            return subprocess.CompletedProcess(command, 0, "1 passed", "")
        junit.write_text(
            '<testsuites><testsuite tests="0" failures="0" errors="0" skipped="0"/></testsuites>'
        )
        return subprocess.CompletedProcess(command, exit_code, "no tests ran", "")

    monkeypatch.setattr(runner.subprocess, "run", execute)
    assert runner.run_profile(root, cache, "testmon", ["tests"]) == 0
    if change == "python":
        source.write_text("def test_a(): assert False\n")
    elif change == "database":
        database.write_bytes(b"changed database")
    elif change == "missing-database":
        database.unlink()
    elif change == "journal":
        (cache / "testmon-wal").write_bytes(b"unexpected journal")
    status = runner.run_profile(root, cache, "testmon", ["tests"])
    assert (status == 0) == (change == "none")
    assert (cache / "fingerprint").exists() == (change == "none")
