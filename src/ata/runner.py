"""Run the agent on one target, from a repository folder to a finished report.

This is the single entry point the command line and the evaluation scripts share. It
wires the run together: a private copy of the repository, the index over that copy,
the sandbox, the models, and the graph.
"""

import asyncio
import hashlib
import json
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from langchain_core.runnables import RunnableConfig
from langgraph.types import StateSnapshot

from ata.graph import AgentGraph, build_graph, recursion_limit
from ata.models import ModelRegistry
from ata.nodes.prepare_env import SNAPSHOT_DIR
from ata.prompts import PromptStore, new_data_token
from ata.repo.ast_index import AstRepoIndex
from ata.repo.snapshot import (
    SnapshotError,
    is_repo_url,
    snapshot_repo,
    validate_repo_ref,
    validate_repo_url,
)
from ata.sandbox.base import Sandbox
from ata.sandbox.docker import DockerSandbox
from ata.schemas import ErrorRecord, RepoRef, StopReason, TargetRef
from ata.settings import Role, Settings
from ata.state import (
    CHECKPOINT_DB,
    AgentState,
    RunContext,
    initial_state,
    open_checkpointer,
)
from ata.tracing import new_run_id, run_config

# The roles a run calls. Their prompts and models are checked before anything else
# happens, so a missing prompt file or API key stops the run before any token is spent.
ROLES_IN_USE: tuple[Role, ...] = (
    "explorer",
    "test_gen",
    "investigator",
    "verifier",
    "minimizer",
    "gaps",
)
MAX_SKIPPED_NOTES = 20


class ResumeError(RuntimeError):
    """A previous run cannot be resumed from a checkpoint."""


@dataclass(frozen=True)
class RunResult:
    run_id: str
    run_dir: Path
    report_markdown: Path
    report_json: Path
    state: AgentState


@dataclass(frozen=True)
class RunStatus:
    """Summary of one run directory and its checkpoint state."""

    run_id: str
    run_dir: Path
    target: str | None
    status: Literal["completed", "interrupted", "node_failed", "no_checkpoint"]
    stop_reason: StopReason | None
    iteration: int
    next_nodes: tuple[str, ...]
    resumable: bool


async def run_agent(
    repo: str | Path,
    target: str,
    *,
    settings: Settings,
    ref: str | None = None,
    user_context: str | None = None,
    models: ModelRegistry | None = None,
    sandbox: Sandbox | None = None,
    run_id: str | None = None,
    tags: Sequence[str] = (),
) -> RunResult:
    """Test one function and write a report.

    Args:
        repo: Folder or git URL of the repository under test. Local folders are only read.
        target: ``pkg.module:function`` or ``pkg.module:Class.method``.
        ref: Branch, tag, or commit to check out when ``repo`` is a URL.
        user_context: An optional note from the developer on expected behaviour.
        models: Replaces the models built from settings. Tests pass scripted fakes.
        sandbox: Replaces the Docker sandbox. Tests pass a fake.
        run_id: Names the run folder and the trace; generated when omitted.
        tags: Extra LangSmith tags, such as an experiment name.

    Raises:
        SnapshotError: the repository folder cannot be copied or cloned.
        TargetNotFoundError: the target does not exist in it.
        PromptError: a prompt file is missing.
        ModelError: a model cannot be created, for example because its API key is missing.
    """
    run_id = run_id or new_run_id()
    # Copying/cloning the repository and reading prompts is blocking work, so it runs in a
    # thread and leaves the event loop free.
    context, state, config = await asyncio.to_thread(
        _prepare, repo, target, settings, ref, user_context, models, sandbox, run_id, tags
    )
    run_dir = context.artifacts_dir
    async with open_checkpointer(run_dir / CHECKPOINT_DB) as checkpointer:
        final = await build_graph(settings, checkpointer=checkpointer).ainvoke(
            state, config=config, context=context
        )
    return _to_run_result(run_id, run_dir, cast(AgentState, final))


async def resume_agent(
    run_id: str,
    *,
    settings: Settings,
    models: ModelRegistry | None = None,
    sandbox: Sandbox | None = None,
    tags: Sequence[str] = (),
    extend_wall_clock: bool = False,
) -> RunResult:
    """Resume an interrupted or failed run from its SQLite checkpoint.

    Args:
        run_id: Name of an existing run folder under ``settings.runs_dir``.
        settings: Configuration for the resumed execution.
        models: Replaces the models built from settings. Tests pass scripted fakes.
        sandbox: Replaces the Docker sandbox. Tests pass a fake.
        tags: Extra LangSmith tags for the resumed trace.
        extend_wall_clock: Reset ``deadline_at`` from ``time.time()`` before resuming.

    Raises:
        ResumeError: the run folder, checkpoint database, or resumable checkpoint is missing,
            or the run already completed.
        SnapshotError: the run's snapshot folder is missing.
        PromptError: a prompt file is missing.
        ModelError: a model cannot be created, for example because its API key is missing.
    """
    context, resolved_models, prompt_version = await asyncio.to_thread(
        _prepare_resume, run_id, settings, models, sandbox
    )
    run_dir = context.artifacts_dir
    async with open_checkpointer(run_dir / CHECKPOINT_DB) as checkpointer:
        graph = build_graph(settings, checkpointer=checkpointer)
        lookup_config: RunnableConfig = {"configurable": {"thread_id": run_id}}
        snapshot = await graph.aget_state(lookup_config)
        if snapshot.created_at is None or not snapshot.values:
            raise ResumeError(f"no checkpoint found for run {run_id!r}")
        saved = cast(AgentState, snapshot.values)
        if "repo" not in saved or "target" not in saved:
            raise ResumeError(f"checkpoint for run {run_id!r} is incomplete")

        target_snapshot = snapshot
        if not snapshot.next:
            stop_reason = saved.get("stop_reason")
            if stop_reason == "node_failed":
                failed_snapshot = await _find_failed_checkpoint(graph, lookup_config)
                if failed_snapshot is None:
                    raise ResumeError(
                        f"run {run_id!r} stopped with node_failed and has no resumable step"
                    )
                target_snapshot = failed_snapshot
                saved = cast(AgentState, failed_snapshot.values)
            else:
                raise ResumeError(
                    f"run {run_id!r} already finished ({stop_reason or 'completed'}); "
                    "nothing to resume"
                )

        invoke_config = run_config(
            run_id=run_id,
            repo=saved["repo"],
            target=saved["target"],
            settings=settings,
            models=resolved_models,
            recursion_limit=recursion_limit(settings),
            prompt_version=prompt_version,
            tags=tags,
        )
        configurable = dict(invoke_config.get("configurable") or {})
        checkpoint_id = target_snapshot.config.get("configurable", {}).get("checkpoint_id")
        if extend_wall_clock:
            updated_config = await graph.aupdate_state(
                target_snapshot.config,
                {"deadline_at": time.time() + settings.budgets.max_wall_clock_s},
            )
            checkpoint_id = updated_config.get("configurable", {}).get("checkpoint_id")
        if checkpoint_id is not None:
            configurable["checkpoint_id"] = checkpoint_id
        invoke_config["configurable"] = configurable

        final = await graph.ainvoke(None, config=invoke_config, context=context)
    return _to_run_result(run_id, run_dir, cast(AgentState, final))


async def inspect_run(run_id: str, *, settings: Settings) -> RunStatus:
    """Read a run folder's checkpoint status without loading models or prompts."""
    run_dir = _resolve_existing_run_dir(run_id, settings)
    db_path = run_dir / CHECKPOINT_DB
    if not db_path.is_file():
        return _status_without_checkpoint(run_id, run_dir)

    async with open_checkpointer(db_path) as checkpointer:
        graph = build_graph(settings, checkpointer=checkpointer)
        lookup_config: RunnableConfig = {"configurable": {"thread_id": run_id}}
        snapshot = await graph.aget_state(lookup_config)
        if snapshot.created_at is None or not snapshot.values:
            return _status_without_checkpoint(run_id, run_dir)

        values = snapshot.values
        target = values.get("target")
        target_display = target.display if isinstance(target, TargetRef) else None
        stop_reason = cast(StopReason | None, values.get("stop_reason"))
        iteration = int(values.get("iteration", 0))
        next_nodes = tuple(snapshot.next)

        if next_nodes:
            return RunStatus(
                run_id=run_id,
                run_dir=run_dir,
                target=target_display,
                status="interrupted",
                stop_reason=stop_reason,
                iteration=iteration,
                next_nodes=next_nodes,
                resumable=True,
            )
        if stop_reason == "node_failed":
            failed = await _find_failed_checkpoint(graph, lookup_config)
            return RunStatus(
                run_id=run_id,
                run_dir=run_dir,
                target=target_display,
                status="node_failed",
                stop_reason=stop_reason,
                iteration=iteration,
                next_nodes=tuple(failed.next) if failed is not None else (),
                resumable=failed is not None,
            )
        return RunStatus(
            run_id=run_id,
            run_dir=run_dir,
            target=target_display,
            status="completed",
            stop_reason=stop_reason,
            iteration=iteration,
            next_nodes=(),
            resumable=False,
        )


async def list_runs(settings: Settings) -> list[RunStatus]:
    """List every run under ``settings.runs_dir``, newest first."""
    runs_root = settings.runs_dir.resolve()
    if not runs_root.is_dir():
        return []
    entries = sorted(
        (entry for entry in runs_root.iterdir() if entry.is_dir()),
        key=lambda entry: entry.name,
        reverse=True,
    )
    return [await inspect_run(entry.name, settings=settings) for entry in entries]


def _prepare(
    repo: str | Path,
    target: str,
    settings: Settings,
    ref: str | None,
    user_context: str | None,
    models: ModelRegistry | None,
    sandbox: Sandbox | None,
    run_id: str,
    tags: Sequence[str],
) -> tuple[RunContext, AgentState, RunnableConfig]:
    """Everything that happens before the graph starts: check, copy, index, locate, wire up.

    The cheap checks come first. A missing prompt file, API key or provider package
    stops the run before the repository is copied/cloned or any image is built.
    """
    wanted = TargetRef.parse(target)
    repo_is_url = is_repo_url(repo)
    if repo_is_url:
        repo_url = validate_repo_url(str(repo))
        clean_ref = validate_repo_ref(ref) if ref is not None else None
        source: str | Path = repo_url
    else:
        if isinstance(repo, str) and ("://" in repo or repo.startswith("ext::")):
            raise SnapshotError(f"unsupported repository URL: {repo!r}")
        if ref is not None:
            raise SnapshotError("--ref can only be used when cloning a repository URL")
        repo_path = Path(repo)
        if not repo_path.is_dir():
            raise SnapshotError(f"repository folder not found: {repo}")
        repo_url = repo_path.resolve().as_posix()
        clean_ref = None
        source = repo_path

    models, prompts, prompt_version = _load_models_and_prompts(settings, models)

    run_dir = (settings.runs_dir / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        snapshot = snapshot_repo(
            source, run_dir / SNAPSHOT_DIR, ref=clean_ref, exclude=[settings.runs_dir]
        )
        index = AstRepoIndex(snapshot.root)
        located = index.resolve_target(wanted)
    except Exception:
        # Nothing ran, so do not leave a half-made run folder behind.
        shutil.rmtree(run_dir, ignore_errors=True)
        raise

    context = RunContext(
        settings=settings,
        models=models,
        prompts=prompts,
        sandbox=sandbox or DockerSandbox(settings.sandbox, artifacts_dir=run_dir),
        repo_index=index,
        artifacts_dir=run_dir,
        data_token=new_data_token(),
    )

    repo_ref = RepoRef(url=repo_url, ref=clean_ref, commit=snapshot.commit)
    state = initial_state(repo_ref, located, settings=settings, user_context=user_context)
    state["errors"] = [
        ErrorRecord(node="snapshot", error_type="skipped_file", message=f"Not copied: {entry}")
        for entry in snapshot.skipped[:MAX_SKIPPED_NOTES]
    ]

    config = run_config(
        run_id=run_id,
        repo=repo_ref,
        target=located,
        settings=settings,
        models=models,
        recursion_limit=recursion_limit(settings),
        prompt_version=prompt_version,
        tags=tags,
    )
    return context, state, config


def _prepare_resume(
    run_id: str,
    settings: Settings,
    models: ModelRegistry | None,
    sandbox: Sandbox | None,
) -> tuple[RunContext, ModelRegistry, str]:
    """Validate an existing run folder, load models/prompts, and rebuild ``RunContext``."""
    run_dir = _resolve_existing_run_dir(run_id, settings)
    db_path = run_dir / CHECKPOINT_DB
    if not db_path.is_file():
        raise ResumeError(f"no checkpoint database found for run {run_id!r}: {db_path}")
    snapshot_dir = run_dir / SNAPSHOT_DIR
    if not snapshot_dir.is_dir():
        raise SnapshotError(f"snapshot folder not found for run {run_id!r}: {snapshot_dir}")

    resolved_models, prompts, prompt_version = _load_models_and_prompts(settings, models)
    index = AstRepoIndex(snapshot_dir)
    context = RunContext(
        settings=settings,
        models=resolved_models,
        prompts=prompts,
        sandbox=sandbox or DockerSandbox(settings.sandbox, artifacts_dir=run_dir),
        repo_index=index,
        artifacts_dir=run_dir,
        data_token=new_data_token(),
    )
    return context, resolved_models, prompt_version


def _load_models_and_prompts(
    settings: Settings, models: ModelRegistry | None
) -> tuple[ModelRegistry, PromptStore, str]:
    resolved_models = models or ModelRegistry(settings.models)
    prompts = PromptStore(settings.prompts_dir)
    versions = [prompts.load(role, resolved_models.spec(role)).version for role in ROLES_IN_USE]
    if settings.agents.explore.mode == "agent":
        _, explorer_agent_version = prompts.load_file(
            "explorer", resolved_models.spec("explorer"), "agent.md"
        )
        versions.append(explorer_agent_version)
    if settings.agents.investigate.mode == "agent":
        _, agent_version = prompts.load_file(
            "investigator", resolved_models.spec("investigator"), "agent.md"
        )
        versions.append(agent_version)
    for role in ROLES_IN_USE:
        resolved_models.get(role)
    prompt_version = hashlib.sha256("".join(versions).encode()).hexdigest()[:12]
    return resolved_models, prompts, prompt_version


def _resolve_existing_run_dir(run_id: str, settings: Settings) -> Path:
    runs_root = settings.runs_dir.resolve()
    run_dir = (runs_root / run_id).resolve()
    if not run_id or run_dir.parent != runs_root:
        raise ResumeError(f"invalid run id: {run_id!r}")
    if not run_dir.is_dir():
        raise ResumeError(f"run folder not found: {run_dir}")
    return run_dir


def _status_without_checkpoint(run_id: str, run_dir: Path) -> RunStatus:
    report_path = run_dir / "report.json"
    if report_path.is_file():
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            target = payload.get("target") or {}
            module = target.get("module")
            qualname = target.get("qualname")
            target_display = f"{module}:{qualname}" if module and qualname else None
            return RunStatus(
                run_id=run_id,
                run_dir=run_dir,
                target=target_display,
                status="completed",
                stop_reason=cast(StopReason | None, payload.get("stop_reason")),
                iteration=int(payload.get("iterations", 0)),
                next_nodes=(),
                resumable=False,
            )
        except (OSError, ValueError, TypeError):
            pass
    return RunStatus(
        run_id=run_id,
        run_dir=run_dir,
        target=None,
        status="no_checkpoint",
        stop_reason=None,
        iteration=0,
        next_nodes=(),
        resumable=False,
    )


async def _find_failed_checkpoint(
    graph: AgentGraph, config: RunnableConfig
) -> StateSnapshot | None:
    async for item in graph.aget_state_history(config):
        if item.next and any(task.error is not None for task in item.tasks):
            return item
    return None


def _to_run_result(run_id: str, run_dir: Path, state: AgentState) -> RunResult:
    return RunResult(
        run_id=run_id,
        run_dir=run_dir,
        report_markdown=run_dir / "report.md",
        report_json=run_dir / "report.json",
        state=state,
    )
