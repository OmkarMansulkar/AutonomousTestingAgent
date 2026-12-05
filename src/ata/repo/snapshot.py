"""Take a private copy of the repository under test.

The agent never works on the original. It copies the source tree into the run's own
folder, and everything afterwards (the index, the sandbox image) is built from that
copy, so nothing the agent does can change the user's repository.

The copy is filtered on the way in:

* version-control data, virtual environments and caches are skipped, because they are
  large and not source;
* symbolic links are skipped, so a link cannot pull a file from outside the repository
  into the sandbox or in front of a model;
* files that commonly hold credentials (``.env``, private keys) are skipped, so a
  secret sitting in the working tree is never copied into an image or shown to a model.

Phase 1 copies a local folder. Phase 6 adds cloning from a repository URL at a pinned
ref or commit.
"""

import fnmatch
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

IGNORED_DIRECTORIES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".eggs",
        ".idea",
        ".vscode",
    }
)
SECRET_PATTERNS = (".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*")
MAX_FILE_BYTES = 2_000_000
MAX_TOTAL_BYTES = 200_000_000
CLONE_TIMEOUT_S = 300.0
_ALLOWED_URL_SCHEMES = frozenset({"http", "https", "ssh", "git", "file"})
_SCP_URL_RE = re.compile(r"^[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:.+$")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:(?:[/\\]|$)")


class SnapshotError(RuntimeError):
    """The repository could not be copied."""


@dataclass(frozen=True)
class Snapshot:
    root: Path
    digest: str
    """Hash of every copied path and its content: two equal snapshots have equal digests."""
    commit: str | None
    """The checked-out commit of the source, when it is a git repository."""
    file_count: int
    skipped: tuple[str, ...]
    """Paths left out, each with the reason, for the run report."""


def is_repo_url(source: str | Path) -> bool:
    """Return True when ``source`` looks like a remote or ``file://`` git URL."""
    if isinstance(source, Path):
        return False
    text = source.strip()
    if not text or _WINDOWS_DRIVE_RE.match(text):
        return False
    parsed = urlparse(text)
    if parsed.scheme.lower() in _ALLOWED_URL_SCHEMES:
        return bool(parsed.netloc or (parsed.scheme.lower() == "file" and parsed.path))
    return bool(_SCP_URL_RE.fullmatch(text))


def validate_repo_url(url: str) -> str:
    """Check that ``url`` is a supported, well-formed git URL without flag injection."""
    cleaned = url.strip()
    if not cleaned or cleaned.startswith("-") or any(ch.isspace() or ch == "\0" for ch in cleaned):
        raise SnapshotError(f"invalid repository URL: {url!r}")
    if not is_repo_url(cleaned):
        raise SnapshotError(f"unsupported repository URL: {url!r}")
    return cleaned


def validate_repo_ref(ref: str) -> str:
    """Check that ``ref`` is a safe branch, tag, or commit reference."""
    cleaned = ref.strip()
    if not cleaned or cleaned.startswith("-") or any(ch.isspace() or ch == "\0" for ch in cleaned):
        raise SnapshotError(f"invalid repository ref: {ref!r}")
    return cleaned


def snapshot_repo(
    source: Path | str,
    destination: Path,
    *,
    ref: str | None = None,
    exclude: Iterable[Path] = (),
) -> Snapshot:
    """Copy ``source`` (local folder or git URL) into ``destination`` and describe it.

    Args:
        source: The repository folder or git URL. Local folders are only read.
        destination: Where the copy goes. Must not exist yet.
        ref: Branch, tag, or commit to check out when ``source`` is a URL.
        exclude: Folders to leave out even though they sit inside ``source``, such as
            the agent's own ``runs`` folder when the agent is pointed at its own tree.
    """
    if is_repo_url(source):
        return clone_repo(str(source), destination, ref=ref, exclude=exclude)
    if isinstance(source, str) and ("://" in source or source.startswith("ext::")):
        raise SnapshotError(f"unsupported repository URL: {source!r}")
    if ref is not None:
        raise SnapshotError("--ref can only be used when cloning a repository URL")
    return _snapshot_local(Path(source), destination, exclude=exclude)


def clone_repo(
    url: str,
    destination: Path,
    *,
    ref: str | None = None,
    exclude: Iterable[Path] = (),
    timeout_s: float = CLONE_TIMEOUT_S,
    git: str = "git",
) -> Snapshot:
    """Clone ``url`` (optionally pinned to ``ref``) into a filtered snapshot at ``destination``."""
    clean_url = validate_repo_url(url)
    clean_ref = validate_repo_ref(ref) if ref is not None else None
    if destination.exists():
        raise SnapshotError(f"snapshot folder already exists: {destination}")

    git_exe = shutil.which(git)
    if git_exe is None:
        raise SnapshotError(
            f"the '{git}' command was not found. Install git to clone repository URLs."
        )

    with tempfile.TemporaryDirectory(prefix="ata-clone-") as tmp:
        clone_dir = Path(tmp) / "repo"
        _clone_into(git_exe, clean_url, clone_dir, ref=clean_ref, timeout_s=timeout_s)
        commit = (
            _run_git(git_exe, ["rev-parse", "HEAD"], cwd=clone_dir, timeout_s=30.0).strip() or None
        )
        return _snapshot_local(
            clone_dir,
            destination,
            exclude=exclude,
            commit_override=commit,
        )


def _snapshot_local(
    source: Path,
    destination: Path,
    *,
    exclude: Iterable[Path] = (),
    commit_override: str | None = None,
) -> Snapshot:
    source = source.resolve()
    if not source.is_dir():
        raise SnapshotError(f"repository folder not found: {source}")
    if destination.exists():
        raise SnapshotError(f"snapshot folder already exists: {destination}")
    excluded = {path.resolve() for path in exclude} | {destination.resolve()}

    digest = hashlib.sha256()
    skipped: list[str] = []
    copied = 0
    total = 0
    for path in _walk(source, excluded, skipped):
        relative = path.relative_to(source)
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            skipped.append(f"{relative.as_posix()} (larger than {MAX_FILE_BYTES} bytes)")
            continue
        total += size
        if total > MAX_TOTAL_BYTES:
            raise SnapshotError(
                f"repository is larger than {MAX_TOTAL_BYTES} bytes after filtering; "
                "point the agent at a smaller folder"
            )
        data = path.read_bytes()
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        digest.update(relative.as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(data).digest())
        copied += 1

    if copied == 0:
        shutil.rmtree(destination, ignore_errors=True)
        raise SnapshotError(f"no files to copy from {source}")
    return Snapshot(
        root=destination,
        digest=digest.hexdigest()[:16],
        commit=commit_override or _git_commit(source),
        file_count=copied,
        skipped=tuple(skipped),
    )


def _clone_into(
    git_exe: str, url: str, clone_dir: Path, *, ref: str | None, timeout_s: float
) -> None:
    if ref is None:
        _run_git(git_exe, ["clone", "--depth", "1", "--", url, str(clone_dir)], timeout_s=timeout_s)
        return
    if _HEX_SHA_RE.fullmatch(ref) or ref.startswith("refs/"):
        _fetch_and_checkout(git_exe, url, clone_dir, ref=ref, timeout_s=timeout_s)
        return
    try:
        _run_git(
            git_exe,
            ["clone", "--depth", "1", "--branch", ref, "--", url, str(clone_dir)],
            timeout_s=timeout_s,
        )
    except SnapshotError as exc:
        message = str(exc)
        if "not found in upstream" in message or "Could not find remote branch" in message:
            shutil.rmtree(clone_dir, ignore_errors=True)
            _fetch_and_checkout(git_exe, url, clone_dir, ref=ref, timeout_s=timeout_s)
        else:
            raise


def _fetch_and_checkout(
    git_exe: str, url: str, clone_dir: Path, *, ref: str, timeout_s: float
) -> None:
    clone_dir.mkdir(parents=True, exist_ok=True)
    _run_git(git_exe, ["init"], cwd=clone_dir, timeout_s=timeout_s)
    _run_git(git_exe, ["remote", "add", "origin", "--", url], cwd=clone_dir, timeout_s=timeout_s)
    try:
        _run_git(
            git_exe,
            ["fetch", "--depth", "1", "origin", "--", ref],
            cwd=clone_dir,
            timeout_s=timeout_s,
        )
        _run_git(
            git_exe,
            ["checkout", "--detach", "FETCH_HEAD"],
            cwd=clone_dir,
            timeout_s=timeout_s,
        )
    except SnapshotError:
        _run_git(git_exe, ["fetch", "origin"], cwd=clone_dir, timeout_s=timeout_s)
        _run_git(git_exe, ["checkout", "--detach", ref], cwd=clone_dir, timeout_s=timeout_s)


def _run_git(
    git_exe: str,
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_s: float,
) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        done = subprocess.run(  # noqa: S603 - executable is resolved by shutil.which and args are fixed
            [git_exe, *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SnapshotError(f"git {args[0]} timed out after {timeout_s:g} seconds") from exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip()[-400:]
        raise SnapshotError(f"git {args[0]} failed: {detail or f'exit code {done.returncode}'}")
    return done.stdout


def _walk(directory: Path, excluded: set[Path], skipped: list[str]) -> Iterable[Path]:
    """Yield regular files in a stable order, pruning what must not be copied."""
    for entry in sorted(directory.iterdir(), key=lambda item: item.name):
        if entry.is_symlink():
            skipped.append(f"{entry.name} (symbolic link)")
        elif entry.is_dir():
            if entry.name in IGNORED_DIRECTORIES or entry.resolve() in excluded:
                continue
            yield from _walk(entry, excluded, skipped)
        elif entry.is_file():
            if any(fnmatch.fnmatch(entry.name, pattern) for pattern in SECRET_PATTERNS):
                skipped.append(f"{entry.name} (may hold credentials)")
            elif entry.suffix != ".pyc":
                yield entry


def _git_commit(source: Path) -> str | None:
    """Read the checked-out commit straight from ``.git``, without running git."""
    git = source / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head or None
        reference = head[len("ref: ") :]
        loose = git / reference
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip() or None
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            sha, _, name = line.partition(" ")
            if name == reference:
                return sha
    except OSError:
        return None
    return None
