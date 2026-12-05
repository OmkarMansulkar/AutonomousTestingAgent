"""The Docker sandbox.

Two kinds of image, two kinds of container:

* A **base image** holds the Python the target runs on plus the pinned test tools. It is
  built once per combination of base image and tool versions, with the network on,
  because the tools come from the package index.
* An **environment image** is the base plus a copy of one repository snapshot. When the
  snapshot includes dependency manifests (``requirements.txt``, ``pyproject.toml``,
  ``setup.py``, or ``setup.cfg``), building the image installs the repository's own
  dependencies inside the build container.
* Every test run and every probe gets a **new container** from the environment image:
  no network, read-only root filesystem, no capabilities, limited memory, CPU and
  process count, a non-root user, and nothing mounted from the host. Input goes in as a
  tar archive on stdin and results come back as a tar archive on stdout.

The ``docker`` command line is driven through subprocesses instead of a Docker SDK. It
adds no dependency, behaves the same on Windows, macOS and Linux, and every call can be
reproduced by hand from the log.
"""

import asyncio
import contextlib
import hashlib
import io
import json
import shutil
import tarfile
import time
import tomllib
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langsmith import traceable

from ata.sandbox.base import BuildResult, ProbeResult, PytestRun
from ata.settings import SandboxSettings

HARNESS_PATH = Path(__file__).with_name("harness.py")
HARNESS_IN_IMAGE = "/opt/ata/harness.py"
REPO_IN_IMAGE = "/workspace/repo"
SANDBOX_USER = "10001:10001"
# What the host accepts back from a container, by file name and size.
_RESULT_FILES = {
    "junit.xml": 5_000_000,
    "coverage.json": 5_000_000,
    "pytest.log": 400_000,
    "probe.log": 400_000,
    "meta.json": 10_000,
}


class SandboxError(RuntimeError):
    """The sandbox itself failed: Docker is unreachable, an image is missing, or a
    container returned something unusable. Distinct from tests failing, which is a
    normal result. Nodes may retry on this error."""


@dataclass(frozen=True)
class _Completed:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool
    overflowed: bool
    duration_s: float


class DockerSandbox:
    def __init__(
        self, settings: SandboxSettings, *, artifacts_dir: Path, docker: str = "docker"
    ) -> None:
        self._settings = settings
        self._artifacts_dir = artifacts_dir
        self._docker = docker
        # Bounds how many containers run at once, which bounds the triage fan-out.
        self._slots = asyncio.Semaphore(settings.max_concurrent_containers)

    # ------------------------------------------------------------------ public API

    @traceable(run_type="tool", name="sandbox.build", process_inputs=lambda inputs: {})
    async def build(self, snapshot_dir: Path) -> BuildResult:
        started = time.monotonic()
        harness = HARNESS_PATH.read_bytes()
        base_tag = self._base_tag()
        env_tag = f"ata-env:{_snapshot_digest(snapshot_dir, harness, base_tag)}"
        if await self._image_exists(env_tag):
            return BuildResult(True, env_tag, "reused existing image", None, _since(started))

        log: list[str] = []
        if not await self._image_exists(base_tag):
            base = await self._build_image(base_tag, _base_context(self._settings))
            log.append(_decode(base.stdout + base.stderr))
            if base.exit_code != 0:
                return self._build_failed(log, started, base)

        env = await self._build_image(env_tag, _env_context(base_tag, snapshot_dir, harness))
        log.append(_decode(env.stdout + env.stderr))
        if env.exit_code != 0:
            return self._build_failed(log, started, env)
        log_path = self._write_log("build.log", "\n".join(log))
        return BuildResult(True, env_tag, self._tail(log[-1]), log_path, _since(started))

    @traceable(
        run_type="tool",
        name="sandbox.run_pytest",
        process_inputs=lambda i: _summary(i),
        process_outputs=lambda o: _outcome(o),
    )
    async def run_pytest(
        self,
        image: str,
        *,
        test_files: Mapping[str, str] | None = None,
        node_ids: Sequence[str] = (),
        coverage_module: str | None = None,
        timeout_s: float | None = None,
    ) -> PytestRun:
        limit = timeout_s or self._settings.test_timeout_s
        request = {
            "mode": "pytest",
            "generated": test_files is not None,
            "node_ids": list(node_ids),
            "coverage_module": coverage_module,
            "per_test_timeout_s": self._settings.per_test_timeout_s,
            "deadline_s": limit,
        }
        done, files = await self._run_harness(image, request, test_files or {}, limit)
        meta = _meta(files)
        log = _decode(files.get("pytest.log", b"")) or _decode(done.stderr)
        log_path = self._write_log(f"pytest-{uuid.uuid4().hex[:8]}.log", log)
        return PytestRun(
            exit_code=meta.get("exit_code"),
            timed_out=done.timed_out or bool(meta.get("timed_out")),
            junit_xml=_text(files, "junit.xml"),
            coverage_json=_text(files, "coverage.json"),
            log_tail=self._tail(log),
            log_path=log_path,
            duration_s=done.duration_s,
        )

    @traceable(run_type="tool", name="sandbox.run_probe", process_inputs=lambda i: _summary(i))
    async def run_probe(
        self, image: str, code: str, *, timeout_s: float | None = None
    ) -> ProbeResult:
        limit = timeout_s or self._settings.probe_timeout_s
        request = {"mode": "probe", "code": code, "deadline_s": limit}
        done, files = await self._run_harness(image, request, {}, limit)
        meta = _meta(files)
        return ProbeResult(
            exit_code=meta.get("exit_code"),
            timed_out=done.timed_out or bool(meta.get("timed_out")),
            stdout_tail=self._tail(_decode(files.get("probe.log", b""))),
            stderr_tail=self._tail(_decode(done.stderr)),
            duration_s=done.duration_s,
        )

    async def check(self) -> str:
        """Return the Docker server version, or raise ``SandboxError`` if it is unreachable."""
        done = await self._exec(["version", "--format", "{{.Server.Version}}"], timeout_s=30)
        if done.exit_code != 0:
            raise SandboxError(
                "Docker is not reachable. Start Docker Desktop and try again. "
                f"Docker said: {_decode(done.stderr).strip()[-300:]}"
            )
        return _decode(done.stdout).strip()

    # ------------------------------------------------------------------ containers

    async def _run_harness(
        self, image: str, request: Mapping[str, Any], tests: Mapping[str, str], limit: float
    ) -> tuple[_Completed, dict[str, bytes]]:
        name = f"ata-{uuid.uuid4().hex[:12]}"
        settings = self._settings
        arguments = [
            "run",
            "--rm",
            "-i",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,size={settings.tmpfs_size}",  # noqa: S108 - the container's own tmpfs
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(settings.pids_limit),
            "--memory",
            settings.memory,
            "--memory-swap",
            settings.memory,
            "--cpus",
            str(settings.cpus),
            "--user",
            SANDBOX_USER,
            "--log-driver",
            "none",
            image,
            "python",
            HARNESS_IN_IMAGE,
        ]
        # The harness stops the run at `limit` and still reports. The host waits a
        # little longer and then kills the container, in case the harness cannot.
        async with self._slots:
            done = await self._exec(
                arguments, stdin=_request_archive(request, tests), timeout_s=limit + 15, kill=name
            )
        if done.timed_out:
            return done, {}
        if done.overflowed:
            raise SandboxError(f"container output exceeded {settings.max_output_bytes} bytes")
        if done.exit_code != 0:
            # 125 to 127 are Docker's own failures (bad image, daemon error), and any
            # other code means the harness crashed. Neither says anything about tests.
            raise SandboxError(
                f"container failed with exit code {done.exit_code}: "
                f"{_decode(done.stderr).strip()[-500:]}"
            )
        return done, _read_results(done.stdout)

    async def _image_exists(self, tag: str) -> bool:
        done = await self._exec(["image", "inspect", "--format", "{{.Id}}", tag], timeout_s=30)
        if done.exit_code != 0 and "No such image" not in _decode(done.stderr):
            raise SandboxError(
                f"docker image inspect failed: {_decode(done.stderr).strip()[-300:]}"
            )
        return done.exit_code == 0

    async def _build_image(self, tag: str, context: bytes) -> _Completed:
        # The build context arrives on stdin as a tar archive built in memory, so the
        # daemon reads exactly the files chosen here and nothing else from the host.
        return await self._exec(
            ["build", "--tag", tag, "-"], stdin=context, timeout_s=self._settings.build_timeout_s
        )

    def _base_tag(self) -> str:
        settings = self._settings
        key = json.dumps([settings.base_image, sorted(settings.harness_packages)])
        return f"ata-base:{hashlib.sha256(key.encode()).hexdigest()[:12]}"

    # ------------------------------------------------------------------ plumbing

    async def _exec(
        self,
        arguments: Sequence[str],
        *,
        stdin: bytes | None = None,
        timeout_s: float,
        kill: str | None = None,
    ) -> _Completed:
        started = time.monotonic()
        executable = shutil.which(self._docker)
        if executable is None:
            raise SandboxError(
                f"the '{self._docker}' command was not found. Install Docker Desktop "
                "and make sure it is running."
            )
        process = await asyncio.create_subprocess_exec(
            executable,
            *arguments,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert process.stdout is not None and process.stderr is not None
        cap = self._settings.max_output_bytes
        work = asyncio.gather(
            _feed(process.stdin, stdin),
            _read_capped(process.stdout, cap),
            _read_capped(process.stderr, cap),
            process.wait(),
        )
        timed_out = False
        try:
            _, out, err, _ = await asyncio.wait_for(asyncio.shield(work), timeout=timeout_s)
        except TimeoutError:
            timed_out = True
            if kill is not None:
                await self._kill_container(kill)
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            _, out, err, _ = await work
        return _Completed(
            exit_code=process.returncode,
            stdout=out[0],
            stderr=err[0],
            timed_out=timed_out,
            overflowed=out[1] or err[1],
            duration_s=_since(started),
        )

    async def _kill_container(self, name: str) -> None:
        # Killing the `docker run` client does not stop the container, so ask the daemon.
        executable = shutil.which(self._docker)
        if executable is None:
            return
        killer = await asyncio.create_subprocess_exec(
            executable,
            "kill",
            name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(killer.wait(), timeout=20)

    def _build_failed(self, log: list[str], started: float, done: _Completed) -> BuildResult:
        if done.timed_out:
            log.append(f"build stopped after {self._settings.build_timeout_s} seconds")
        log_path = self._write_log("build.log", "\n".join(log))
        return BuildResult(False, None, self._tail("\n".join(log)), log_path, _since(started))

    def _write_log(self, name: str, text: str) -> str:
        directory = self._artifacts_dir / "logs"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def _tail(self, text: str) -> str:
        """The end of a log, cut to the size state is allowed to hold."""
        encoded = text.encode("utf-8")
        limit = self._settings.log_tail_bytes
        if len(encoded) <= limit:
            return text
        return encoded[-limit:].decode("utf-8", errors="replace")


# ---------------------------------------------------------------------- archives


def _base_context(settings: SandboxSettings) -> bytes:
    install = [
        "python",
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--disable-pip-version-check",
        "--root-user-action=ignore",
        *settings.harness_packages,
    ]
    # The exec form of RUN needs no shell in the base image.
    dockerfile = f"FROM {settings.base_image}\nRUN {json.dumps(install)}\n"
    return _archive({"Dockerfile": dockerfile.encode()})


def _env_context(base_tag: str, snapshot_dir: Path, harness: bytes) -> bytes:
    lines = [
        f"FROM {base_tag}",
        f"COPY harness.py {HARNESS_IN_IMAGE}",
        f"COPY repo/ {REPO_IN_IMAGE}/",
        f"WORKDIR {REPO_IN_IMAGE}",
    ]
    for install_args in _dependency_install_commands(snapshot_dir):
        cmd = [
            "python",
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--disable-pip-version-check",
            "--root-user-action=ignore",
            *install_args,
        ]
        lines.append(f"RUN {json.dumps(cmd)}")
    dockerfile = "\n".join(lines) + "\n"
    files = {"Dockerfile": dockerfile.encode(), "harness.py": harness}
    for path in _snapshot_files(snapshot_dir):
        files[f"repo/{path.relative_to(snapshot_dir).as_posix()}"] = path.read_bytes()
    return _archive(files, directories=("repo",))


def _dependency_install_commands(snapshot_dir: Path) -> list[list[str]]:
    """Pip install arguments for the target repository's declared dependencies."""
    commands: list[list[str]] = []
    if (snapshot_dir / "requirements.txt").is_file():
        commands.append(["-r", "requirements.txt"])
    if _is_installable_package(snapshot_dir):
        commands.append(["-e", "."])
    return commands


def _is_installable_package(snapshot_dir: Path) -> bool:
    if (snapshot_dir / "setup.py").is_file() or (snapshot_dir / "setup.cfg").is_file():
        return True
    pyproject = snapshot_dir / "pyproject.toml"
    if not pyproject.is_file():
        return False
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    tool = data.get("tool")
    return (
        "project" in data or "build-system" in data or (isinstance(tool, dict) and "poetry" in tool)
    )


def _request_archive(request: Mapping[str, Any], tests: Mapping[str, str]) -> bytes:
    files = {"request.json": json.dumps(request).encode()}
    for name, source in tests.items():
        files[f"tests/{name}"] = source.encode("utf-8")
    return _archive(files)


def _archive(files: Mapping[str, bytes], *, directories: Sequence[str] = ()) -> bytes:
    """A tar archive with fixed ownership and permissions.

    Modes are set here instead of copied from disk: Windows has no Unix permission bits,
    and the files must be readable by the sandbox user whatever the host is.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for directory in directories:
            entry = tarfile.TarInfo(directory)
            entry.type = tarfile.DIRTYPE
            entry.mode = 0o755
            archive.addfile(entry)
        for name in sorted(files):
            entry = tarfile.TarInfo(name)
            entry.size = len(files[name])
            entry.mode = 0o644
            archive.addfile(entry, io.BytesIO(files[name]))
    return buffer.getvalue()


def _read_results(payload: bytes) -> dict[str, bytes]:
    """Pick the expected result files out of what a container sent back.

    The archive is untrusted. Nothing is extracted to disk: only regular files with an
    expected name and a sane size are read, straight into memory.
    """
    results: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
            for member in archive:
                limit = _RESULT_FILES.get(member.name)
                if limit is None or not member.isfile() or member.size > limit:
                    continue
                source = archive.extractfile(member)
                if source is not None:
                    results[member.name] = source.read(limit)
    except (tarfile.TarError, EOFError) as exc:
        raise SandboxError(f"container returned an unreadable result archive: {exc}") from exc
    return results


def _snapshot_files(snapshot_dir: Path) -> list[Path]:
    return sorted(
        path for path in snapshot_dir.rglob("*") if path.is_file() and not path.is_symlink()
    )


def _snapshot_digest(snapshot_dir: Path, harness: bytes, base_tag: str) -> str:
    """Identifies an environment image by what goes into it, so an unchanged snapshot
    reuses its image and any change to the code, the harness or the base rebuilds it."""
    digest = hashlib.sha256(base_tag.encode())
    digest.update(hashlib.sha256(harness).digest())
    for path in _snapshot_files(snapshot_dir):
        digest.update(path.relative_to(snapshot_dir).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


# ----------------------------------------------------------------------- helpers


async def _feed(stream: asyncio.StreamWriter | None, data: bytes | None) -> None:
    if stream is None:
        return
    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
        if data:
            stream.write(data)
            await stream.drain()
        stream.close()
        await stream.wait_closed()


async def _read_capped(stream: asyncio.StreamReader, limit: int) -> tuple[bytes, bool]:
    """Read a stream to its end but keep at most ``limit`` bytes.

    Reading continues past the limit so the child never blocks on a full pipe; the
    extra bytes are dropped and the overflow is reported.
    """
    chunks: list[bytes] = []
    kept = 0
    overflowed = False
    while chunk := await stream.read(65536):
        room = limit - kept
        if room > 0:
            chunks.append(chunk[:room])
            kept += len(chunks[-1])
        if len(chunk) > room:
            overflowed = True
    return b"".join(chunks), overflowed


def _meta(files: Mapping[str, bytes]) -> dict[str, Any]:
    try:
        loaded = json.loads(files.get("meta.json", b"{}"))
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _text(files: Mapping[str, bytes], name: str) -> str | None:
    return _decode(files[name]) if name in files else None


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _since(started: float) -> float:
    return round(time.monotonic() - started, 3)


def _outcome(run: Any) -> dict[str, Any]:
    """What a trace records about a pytest run: the verdict and the end of the log.

    The JUnit and coverage files can be megabytes and are parsed into state anyway, so
    a trace keeps only their sizes.
    """
    if not isinstance(run, PytestRun):
        return {"output": repr(run)[:200]}
    return {
        "exit_code": run.exit_code,
        "timed_out": run.timed_out,
        "duration_s": run.duration_s,
        "junit_chars": len(run.junit_xml or ""),
        "coverage_chars": len(run.coverage_json or ""),
        "log_tail": run.log_tail,
    }


def _summary(inputs: dict[str, Any]) -> dict[str, Any]:
    """What a trace records about a sandbox call: sizes and names, not file contents."""
    summary: dict[str, Any] = {
        key: value for key, value in inputs.items() if key in ("image", "timeout_s", "node_ids")
    }
    tests = inputs.get("test_files")
    if tests is not None:
        summary["test_files"] = sorted(tests)
    if "code" in inputs:
        summary["code_chars"] = len(inputs["code"])
    return summary
