"""prepare_env: build the sandbox image, verify target import, and run baseline tests."""

import time
from typing import Any

from langgraph.runtime import Runtime

from ata.repo.ast_index import is_test_file
from ata.repo.index import RepoIndex
from ata.sandbox.results import parse_baseline_failures
from ata.schemas import EnvInfo, ErrorRecord, TargetRef
from ata.state import AgentState, RunContext

SNAPSHOT_DIR = "snapshot"


async def prepare_env(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    snapshot_dir = ctx.artifacts_dir / SNAPSHOT_DIR
    target = state["target"]

    build = await ctx.sandbox.build(snapshot_dir)
    if not build.ok or build.image is None:
        return _env_failure("The sandbox image could not be built.", build.log_tail)

    probe = await ctx.sandbox.run_probe(build.image, import_check(target))
    if probe.timed_out or probe.exit_code != 0:
        return _env_failure(
            f"{target.display} could not be imported inside the sandbox.", probe.stdout_tail
        )

    version = probe.stdout_tail.strip().splitlines()[-1].removeprefix("python ")

    baseline_failures: tuple[str, ...] = ()
    errors: list[ErrorRecord] = []
    if _has_repo_tests(ctx.repo_index):
        baseline = await ctx.sandbox.run_pytest(build.image)
        if baseline.timed_out:
            errors.append(
                ErrorRecord(
                    node="prepare_env",
                    error_type="baseline_timeout",
                    message="The repository's own test suite timed out during the baseline check.",
                )
            )
        elif baseline.junit_xml is None and baseline.exit_code not in (0, 5):
            errors.append(
                ErrorRecord(
                    node="prepare_env",
                    error_type="baseline_error",
                    message=(
                        "The repository's own test suite could not run during the baseline check: "
                        f"{baseline.log_tail or f'exit code {baseline.exit_code}'}"
                    )[:1000],
                )
            )
        else:
            baseline_failures = parse_baseline_failures(baseline.junit_xml)

    update: dict[str, Any] = {
        "env": EnvInfo(
            image=build.image,
            snapshot_dir=str(snapshot_dir),
            python_version=version,
            baseline_failures=baseline_failures,
            log_path=build.log_path,
        ),
        # Building the image does not count against the run's time budget, so the
        # deadline starts again from here.
        "deadline_at": time.time() + ctx.settings.budgets.max_wall_clock_s,
    }
    if errors:
        update["errors"] = errors
    return update


def _has_repo_tests(index: RepoIndex) -> bool:
    return any(
        is_test_file(path) and path != "conftest.py" and not path.endswith("/conftest.py")
        for path in index.python_files()
    )


def import_check(target: TargetRef) -> str:
    """A snippet that imports the target and prints the Python version.

    The module and qualified name are embedded with ``repr``, and ``TargetRef.parse``
    only accepts dotted identifiers, so the snippet cannot be bent into other code.
    """
    return (
        "import importlib, sys\n"
        f"target = importlib.import_module({target.module!r})\n"
        f"for part in {target.qualname!r}.split('.'):\n"
        "    target = getattr(target, part)\n"
        "if not callable(target):\n"
        "    raise SystemExit('the target is not callable')\n"
        "print('python ' + sys.version.split()[0])\n"
    )


def _env_failure(summary: str, detail: str) -> dict[str, Any]:
    message = f"{summary}\n{detail}".strip()
    return {
        "stop_reason": "env_failure",
        "errors": [ErrorRecord(node="prepare_env", error_type="env_failure", message=message)],
    }
