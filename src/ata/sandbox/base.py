"""The sandbox contract.

Nodes talk to this protocol, never to Docker, so another backend (gVisor, a hosted
sandbox) can replace the first one without touching a node, and unit tests can run
against a fake with no Docker at all.

This is the Phase 0 cut of the interface. Phase 1 implements it for Docker and may
adjust it once it has been exercised against real containers.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class BuildResult:
    ok: bool
    image: str | None
    """The image to pass to later runs; ``None`` when the build failed."""
    log_tail: str
    log_path: str | None
    duration_s: float


@dataclass(frozen=True)
class PytestRun:
    exit_code: int | None
    """``None`` when the run was killed before pytest could exit."""
    timed_out: bool
    junit_xml: str | None
    coverage_json: str | None
    log_tail: str
    log_path: str | None
    duration_s: float


@dataclass(frozen=True)
class ProbeResult:
    exit_code: int | None
    timed_out: bool
    stdout_tail: str
    stderr_tail: str
    duration_s: float


@runtime_checkable
class Sandbox(Protocol):
    """Runs untrusted code: the repository's own, and tests a model wrote.

    Implementations must give every call a fresh container with no network, no host
    mounts and no host environment variables. Only ``build`` may reach the network,
    because installing dependencies needs the package index.
    """

    async def build(self, snapshot_dir: Path) -> BuildResult:
        """Copy the snapshot in, install its dependencies and save the result as an image."""
        ...

    async def run_pytest(
        self,
        image: str,
        *,
        test_files: Mapping[str, str] | None = None,
        node_ids: Sequence[str] = (),
        coverage_module: str | None = None,
        timeout_s: float | None = None,
    ) -> PytestRun:
        """Run pytest in a new container.

        Args:
            image: An image returned by ``build``.
            test_files: Generated test files to add, as ``relative path -> source``.
                ``None`` runs the repository's own tests, which is the baseline run.
            node_ids: Restrict the run to these pytest node ids; empty runs everything.
            coverage_module: Measure branch coverage of this module when set.
            timeout_s: Kill the container after this long; ``None`` uses the configured limit.
        """
        ...

    async def run_probe(
        self, image: str, code: str, *, timeout_s: float | None = None
    ) -> ProbeResult:
        """Run a short snippet against the target and report what happened."""
        ...
