"""The parts of the Docker sandbox that need no Docker: archives, tags, result reading."""

import ast
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

from ata.sandbox.base import Sandbox
from ata.sandbox.docker import (
    HARNESS_PATH,
    DockerSandbox,
    SandboxError,
    _archive,
    _base_context,
    _env_context,
    _read_results,
    _request_archive,
    _snapshot_digest,
    _summary,
)
from ata.settings import Settings


def members(payload: bytes) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        return {member.name: member for member in archive.getmembers()}


def content(payload: bytes, name: str) -> str:
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        handle = archive.extractfile(name)
        assert handle is not None
        return handle.read().decode()


def tar_of(entries: list[tarfile.TarInfo], data: dict[str, bytes] | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for entry in entries:
            body = (data or {}).get(entry.name)
            if body is not None:
                entry.size = len(body)
            archive.addfile(entry, io.BytesIO(body) if body is not None else None)
    return buffer.getvalue()


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    root = tmp_path / "snapshot"
    (root / "pkg").mkdir(parents=True)
    # Written as bytes: in text mode Windows would turn each newline into CRLF, and
    # these tests compare the archived bytes.
    (root / "pkg" / "__init__.py").write_bytes(b"")
    (root / "pkg" / "mod.py").write_bytes(b"def f():\n    return 1\n")
    return root


def test_the_sandbox_satisfies_the_protocol(settings: Settings, tmp_path: Path) -> None:
    assert isinstance(DockerSandbox(settings.sandbox, artifacts_dir=tmp_path), Sandbox)


def test_archives_set_their_own_permissions_whatever_the_host_is() -> None:
    entries = members(_archive({"b.txt": b"b", "a.txt": b"a"}, directories=("repo",)))
    assert list(entries) == ["repo", "a.txt", "b.txt"]
    assert entries["a.txt"].mode == 0o644 and entries["repo"].mode == 0o755
    assert entries["a.txt"].uid == 0 and entries["a.txt"].isfile()


def test_the_base_image_installs_the_pinned_tools_without_a_shell(settings: Settings) -> None:
    dockerfile = content(_base_context(settings.sandbox), "Dockerfile")
    assert dockerfile.startswith(f"FROM {settings.sandbox.base_image}\n")
    run_line = dockerfile.splitlines()[1]
    assert run_line.startswith("RUN [") and "sh -c" not in run_line
    command = json.loads(run_line.removeprefix("RUN "))
    assert command[:4] == ["python", "-m", "pip", "install"]
    assert command[-3:] == list(settings.sandbox.harness_packages)
    assert all("==" in package for package in settings.sandbox.harness_packages), "tools are pinned"


def test_the_environment_image_copies_the_snapshot_and_runs_nothing(snapshot: Path) -> None:
    payload = _env_context("ata-base:abc", snapshot, b"# harness")
    dockerfile = content(payload, "Dockerfile")
    assert "RUN" not in dockerfile, "building the environment image executes no repository code"
    assert dockerfile.startswith("FROM ata-base:abc\n")
    assert set(members(payload)) == {
        "Dockerfile",
        "harness.py",
        "repo",
        "repo/pkg/__init__.py",
        "repo/pkg/mod.py",
    }
    assert content(payload, "repo/pkg/mod.py") == "def f():\n    return 1\n"


def test_environment_image_installs_declared_dependencies(snapshot: Path) -> None:
    (snapshot / "requirements.txt").write_bytes(b"pydantic>=2.0\n")
    (snapshot / "pyproject.toml").write_bytes(b'[project]\nname = "pkg"\nversion = "0.1.0"\n')
    payload = _env_context("ata-base:abc", snapshot, b"# harness")
    dockerfile = content(payload, "Dockerfile")
    run_lines = [line for line in dockerfile.splitlines() if line.startswith("RUN ")]
    assert len(run_lines) == 2
    assert json.loads(run_lines[0].removeprefix("RUN "))[-2:] == ["-r", "requirements.txt"]
    assert json.loads(run_lines[1].removeprefix("RUN "))[-2:] == ["-e", "."]


def test_environment_image_ignores_tool_only_pyproject(snapshot: Path) -> None:
    (snapshot / "pyproject.toml").write_bytes(b"[tool.ruff]\nline-length = 100\n")
    payload = _env_context("ata-base:abc", snapshot, b"# harness")
    dockerfile = content(payload, "Dockerfile")
    assert "RUN" not in dockerfile


def test_the_image_tag_follows_the_snapshot_the_harness_and_the_base(snapshot: Path) -> None:
    digest = _snapshot_digest(snapshot, b"harness", "ata-base:1")
    assert digest == _snapshot_digest(snapshot, b"harness", "ata-base:1")
    assert digest != _snapshot_digest(snapshot, b"harness v2", "ata-base:1")
    assert digest != _snapshot_digest(snapshot, b"harness", "ata-base:2")
    (snapshot / "pkg" / "mod.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    assert digest != _snapshot_digest(snapshot, b"harness", "ata-base:1")


def test_a_request_carries_its_test_files() -> None:
    payload = _request_archive({"mode": "pytest"}, {"test_t001.py": "def test_x(): pass\n"})
    assert json.loads(content(payload, "request.json")) == {"mode": "pytest"}
    assert content(payload, "tests/test_t001.py") == "def test_x(): pass\n"


def test_only_expected_plain_files_are_read_back_from_a_container() -> None:
    link = tarfile.TarInfo("junit.xml")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/passwd"
    hostile = tar_of(
        [
            tarfile.TarInfo("meta.json"),
            tarfile.TarInfo("../../outside.txt"),
            tarfile.TarInfo("/etc/cron.d/job"),
            tarfile.TarInfo("unexpected.bin"),
            link,
        ],
        {
            "meta.json": b'{"exit_code": 1}',
            "../../outside.txt": b"x",
            "/etc/cron.d/job": b"x",
            "unexpected.bin": b"x",
        },
    )
    assert _read_results(hostile) == {"meta.json": b'{"exit_code": 1}'}


def test_an_oversized_result_file_is_ignored() -> None:
    big = tarfile.TarInfo("meta.json")
    payload = tar_of([big], {"meta.json": b"x" * 20_000})
    assert _read_results(payload) == {}


def test_garbage_instead_of_an_archive_is_a_sandbox_error() -> None:
    with pytest.raises(SandboxError, match="unreadable result archive"):
        _read_results(b"this is not a tar archive at all")


def test_traces_record_names_and_sizes_not_file_contents() -> None:
    inputs = {
        "self": object(),
        "image": "ata-env:1",
        "test_files": {"test_t001.py": "secret source"},
        "code": "print(1)",
        "timeout_s": 5,
    }
    summary = _summary(inputs)
    assert summary == {
        "image": "ata-env:1",
        "timeout_s": 5,
        "test_files": ["test_t001.py"],
        "code_chars": 8,
    }


async def test_a_missing_docker_command_is_explained(settings: Settings, tmp_path: Path) -> None:
    sandbox = DockerSandbox(
        settings.sandbox, artifacts_dir=tmp_path, docker="no-such-docker-command"
    )
    with pytest.raises(SandboxError, match="Install Docker Desktop"):
        await sandbox.check()


def test_the_harness_uses_no_syntax_newer_than_python_3_8() -> None:
    """The harness runs on the target repository's Python, which can be an old one."""
    source = HARNESS_PATH.read_text(encoding="utf-8")
    ast.parse(source, feature_version=(3, 8))
    imported = {
        node.names[0].name.split(".")[0] if isinstance(node, ast.Import) else node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import | ast.ImportFrom)
    }
    assert imported <= {"__future__", *sys.stdlib_module_names}, "standard library only"
