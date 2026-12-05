"""The program that runs inside a sandbox container.

It is copied into the image and started once per container. The host sends a tar
archive on standard input (a request plus any test files) and reads a tar archive back
from standard output (JUnit XML, coverage JSON, the pytest log). Nothing is mounted from
the host and nothing is written outside ``/tmp``, so the container needs no volumes and
runs with a read-only root filesystem.

Standard library only, and no syntax newer than Python 3.8, because this file runs on
whatever Python the target repository needs, not on the agent's Python.

The code under test runs in a child process as the same user as this harness, so it can
tamper with the files returned here. That is accepted: the host treats everything that
comes back as untrusted data, and the worst a hostile repository can do is spoil the
results of its own run.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

WORK = Path("/tmp/ata")  # noqa: S108 - inside the container /tmp is its private tmpfs
TESTS = WORK / "tests"
OUT = WORK / "out"
REPO = Path("/workspace/repo")
MAX_LOG_BYTES = 200_000
SAFE_TEST_NAME = re.compile(r"^[A-Za-z0-9_]+\.py$")


def main() -> int:
    TESTS.mkdir(parents=True)
    OUT.mkdir(parents=True)

    request = unpack(sys.stdin.buffer.read())
    started = time.monotonic()
    if request["mode"] == "pytest":
        exit_code, timed_out = run_pytest(request)
    elif request["mode"] == "probe":
        exit_code, timed_out = run_probe(request)
    else:
        raise SystemExit(f"unknown mode: {request['mode']!r}")

    meta = {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_s": round(time.monotonic() - started, 3),
    }
    (OUT / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    sys.stdout.buffer.write(pack())
    sys.stdout.buffer.flush()
    return 0


def unpack(payload: bytes) -> dict[str, Any]:
    """Read the request and write the test files it came with."""
    request = None
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        for member in archive.getmembers():
            source = archive.extractfile(member) if member.isfile() else None
            if source is None:
                continue
            data = source.read()
            if member.name == "request.json":
                request = json.loads(data.decode("utf-8"))
            elif member.name.startswith("tests/"):
                name = member.name[len("tests/") :]
                if not SAFE_TEST_NAME.match(name):
                    raise SystemExit(f"refusing test file name: {name!r}")
                (TESTS / name).write_bytes(data)
    if not isinstance(request, dict):
        raise SystemExit("no request.json in the input archive")
    return request


def child_env() -> dict[str, str]:
    """The environment for code under test: fixed values, nothing inherited but PATH."""
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": "/tmp",  # noqa: S108
        "PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "src")]),
        "PYTHONDONTWRITEBYTECODE": "1",
        # A fixed hash seed makes set and dict ordering repeatable, so a rerun of a
        # failing test sees the same behaviour.
        "PYTHONHASHSEED": "0",
        "COVERAGE_FILE": str(WORK / ".coverage"),
    }


def run_pytest(request: dict[str, Any]) -> tuple[int | None, bool]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-q",
        "--tb=short",
        # Without this, one test file that fails to import stops the whole session
        # and every other test goes unreported.
        "--continue-on-collection-errors",
        "-o",
        "junit_family=xunit2",
        f"--junitxml={OUT / 'junit.xml'}",
        f"--timeout={request['per_test_timeout_s']}",
    ]
    node_ids = list(request.get("node_ids") or [])
    if request.get("generated"):
        # Generated tests run under our own empty config, so the repository's pytest
        # settings and conftest files cannot change how they are collected.
        config = TESTS / "pytest.ini"
        config.write_text("[pytest]\n", encoding="utf-8")
        command += ["-c", str(config), "--rootdir", str(TESTS)]
        targets = [str(TESTS / node) for node in node_ids] or [str(TESTS)]
    else:
        targets = node_ids  # empty means: the repository's own tests, its own config

    module = request.get("coverage_module")
    if module:
        command += [
            f"--cov={module}",
            "--cov-branch",
            f"--cov-report=json:{OUT / 'coverage.json'}",
            "--cov-report=",
        ]
    return run_logged(command + targets, OUT / "pytest.log", request["deadline_s"])


def run_probe(request: dict[str, Any]) -> tuple[int | None, bool]:
    script = WORK / "probe.py"
    script.write_text(request["code"], encoding="utf-8")
    return run_logged([sys.executable, str(script)], OUT / "probe.log", request["deadline_s"])


def run_logged(command: list[str], log_path: Path, deadline_s: float) -> tuple[int | None, bool]:
    """Run a command with its output sent to a file; return (exit code, timed out)."""
    exit_code: int | None
    timed_out = False
    with log_path.open("wb") as log:
        process = subprocess.Popen(  # noqa: S603 - the command is built above, no shell
            command,
            cwd=str(REPO),
            env=child_env(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            exit_code = process.wait(timeout=deadline_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            exit_code = None
            timed_out = True
    keep_tail(log_path, MAX_LOG_BYTES)
    return exit_code, timed_out


def keep_tail(path: Path, limit: int) -> None:
    data = path.read_bytes()
    if len(data) > limit:
        path.write_bytes(b"[... earlier output dropped ...]\n" + data[-limit:])


def pack() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and not path.is_symlink():
                archive.add(str(path), arcname=path.name)
    return buffer.getvalue()


if __name__ == "__main__":
    sys.exit(main())
