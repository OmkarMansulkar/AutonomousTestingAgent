"""The ``ata`` command.

``ata run <repo> --target pkg.module:function``
    Test one function and write a report under ``runs/<run id>/``.

``ata resume <run id>``
    Resume an interrupted or failed run from its SQLite checkpoint.

``ata runs``
    List runs under ``runs/`` and their checkpoint status.

``ata doctor``
    Check that this machine is ready: configuration, prompts, Docker, API keys, tracing.
    With ``--live`` it also makes one very small call to each configured model.
"""

import argparse
import asyncio
import importlib.util
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from langchain_core.tracers.langchain import wait_for_all_tracers
from pydantic import BaseModel, Field

from ata.llm import call_structured
from ata.models import ModelError, ModelRegistry
from ata.prompts import PromptError, PromptStore
from ata.repo.ast_index import TargetNotFoundError
from ata.repo.snapshot import SnapshotError
from ata.runner import (
    ROLES_IN_USE,
    ResumeError,
    RunResult,
    list_runs,
    resume_agent,
    run_agent,
)
from ata.sandbox.docker import DockerSandbox, SandboxError
from ata.settings import ROLES, Role, Settings, SettingsError, load_settings
from ata.state import total_tokens
from ata.tracing import tracing_enabled, tracing_problem

EXIT_OK = 0
EXIT_RUN_FAILED = 1
EXIT_USAGE = 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        settings = load_settings(arguments.config)
    except SettingsError as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        if arguments.command == "run":
            return asyncio.run(_run(arguments, settings))
        if arguments.command == "resume":
            return asyncio.run(_resume(arguments, settings))
        if arguments.command == "runs":
            return asyncio.run(_runs(settings))
        return asyncio.run(_doctor(settings, live=arguments.live))
    finally:
        # Traces are uploaded in the background. Without this wait, a short run can
        # exit before its trace has been sent.
        if tracing_enabled():
            wait_for_all_tracers()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ata", description="Autonomous Testing Agent")
    parser.add_argument("--config", help="path to the YAML config (default: config/default.yaml)")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="test one function and write a bug report")
    run.add_argument("repo", help="folder or git URL of the repository under test")
    run.add_argument("--ref", help="branch, tag, or commit to check out when cloning a URL")
    run.add_argument(
        "--target", required=True, help="pkg.module:function or pkg.module:Class.method"
    )
    run.add_argument("--context", help="a note on expected behaviour")
    run.add_argument("--context-file", type=Path, help="a file holding that note")
    run.add_argument("--run-id", help="name for the run folder (default: a timestamp)")
    run.add_argument(
        "--explore-mode",
        choices=["fixed", "agent"],
        help="override agents.explore.mode for this run",
    )
    run.add_argument(
        "--investigate-mode",
        choices=["fixed", "agent"],
        help="override agents.investigate.mode for this run",
    )

    resume = commands.add_parser("resume", help="resume an interrupted or failed run")
    resume.add_argument("run_id", help="id of the run folder under runs/")
    resume.add_argument(
        "--explore-mode",
        choices=["fixed", "agent"],
        help="override agents.explore.mode when resuming",
    )
    resume.add_argument(
        "--investigate-mode",
        choices=["fixed", "agent"],
        help="override agents.investigate.mode when resuming",
    )
    resume.add_argument(
        "--extend-wall-clock",
        action="store_true",
        help="reset the wall-clock deadline from now before resuming",
    )

    commands.add_parser("runs", help="list runs and their checkpoint status")

    doctor = commands.add_parser("doctor", help="check that this machine is ready to run")
    doctor.add_argument("--live", action="store_true", help="also make one small call per model")
    return parser


# ----------------------------------------------------------------------------- run


def _apply_mode_overrides(settings: Settings, arguments: argparse.Namespace) -> Settings:
    if arguments.explore_mode is None and arguments.investigate_mode is None:
        return settings
    agents = settings.agents
    if arguments.explore_mode is not None:
        agents = agents.model_copy(
            update={"explore": agents.explore.model_copy(update={"mode": arguments.explore_mode})}
        )
    if arguments.investigate_mode is not None:
        agents = agents.model_copy(
            update={
                "investigate": agents.investigate.model_copy(
                    update={"mode": arguments.investigate_mode}
                )
            }
        )
    return settings.model_copy(update={"agents": agents})


def _finish_run(result: RunResult, *, seconds: float) -> int:
    print(summarise(result, seconds=seconds))
    failed = result.state["stop_reason"] in ("env_failure", "node_failed")
    return EXIT_RUN_FAILED if failed else EXIT_OK


async def _run(arguments: argparse.Namespace, settings: Settings) -> int:
    settings = _apply_mode_overrides(settings, arguments)
    note = arguments.context
    if arguments.context_file is not None:
        note = arguments.context_file.read_text(encoding="utf-8")
    problem = tracing_problem()
    if problem:
        print(f"Warning: {problem}", file=sys.stderr)

    started = time.monotonic()
    try:
        result = await run_agent(
            arguments.repo,
            arguments.target,
            settings=settings,
            ref=arguments.ref,
            user_context=note,
            run_id=arguments.run_id,
        )
    except (
        SnapshotError,
        TargetNotFoundError,
        PromptError,
        ModelError,
        ValueError,
        FileExistsError,
    ) as exc:
        print(f"Cannot start: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return _finish_run(result, seconds=time.monotonic() - started)


async def _resume(arguments: argparse.Namespace, settings: Settings) -> int:
    settings = _apply_mode_overrides(settings, arguments)
    problem = tracing_problem()
    if problem:
        print(f"Warning: {problem}", file=sys.stderr)

    started = time.monotonic()
    try:
        result = await resume_agent(
            arguments.run_id,
            settings=settings,
            extend_wall_clock=arguments.extend_wall_clock,
        )
    except (
        ResumeError,
        SnapshotError,
        PromptError,
        ModelError,
        ValueError,
    ) as exc:
        print(f"Cannot resume: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return _finish_run(result, seconds=time.monotonic() - started)


async def _runs(settings: Settings) -> int:
    statuses = await list_runs(settings)
    if not statuses:
        print(f"No runs found under {settings.runs_dir}.")
        return EXIT_OK
    for item in statuses:
        target = item.target or "-"
        if item.status == "interrupted":
            detail = f"next: {', '.join(item.next_nodes)}"
        elif item.status == "node_failed":
            next_text = f", next: {', '.join(item.next_nodes)}" if item.next_nodes else ""
            detail = f"resumable{next_text}" if item.resumable else "not resumable"
        elif item.stop_reason:
            detail = item.stop_reason
        else:
            detail = "-"
        print(f"{item.run_id}  {item.status:<13}  {target:<32}  iter={item.iteration}  {detail}")
    return EXIT_OK


def summarise(result: RunResult, *, seconds: float) -> str:
    state = result.state
    findings = list(state["findings"].values())

    def count(classification: str) -> int:
        return len([item for item in findings if item.classification == classification])

    outcomes = [item.outcome for item in state["results"].values()]
    open_questions = len(state["spec"].open_questions) if state["spec"] else 0
    lines = [
        f"Target        {state['target'].display}",
        f"Stopped       {state['stop_reason']}",
        f"Iterations    {state['iteration']}",
        f"Tests         {len(state['tests'])} generated, {outcomes.count('passed')} passed, "
        f"{len(outcomes) - outcomes.count('passed')} failed",
        f"Bugs          {count('real_bug')}",
        f"Questions     {count('ambiguous_intent') + open_questions}",
        f"Discarded     {count('incorrect_test')} tests",
        f"Environment   {count('environment')} problems",
        f"Tokens        {total_tokens(state):,}",
        f"Time          {seconds:.0f} s",
        f"Report        {result.report_markdown}",
    ]
    for record in state["errors"]:
        if record.error_type in ("env_failure", "timeout") or record.node not in (
            "snapshot",
            "generate_tests",
            "assess",
        ):
            lines.append(f"Problem       {record.node}: {record.message.splitlines()[0][:200]}")
    return "\n".join(lines)


# -------------------------------------------------------------------------- doctor


class Ping(BaseModel):
    """The answer to the doctor's check."""

    word: str = Field(description="The word you were asked to return.")
    number: int = Field(description="The number you were asked to return.")


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


async def _doctor(settings: Settings, *, live: bool) -> int:
    failures = 0

    def report(ok: bool | None, label: str, detail: str) -> None:
        nonlocal failures
        mark = "INFO" if ok is None else "OK  " if ok else "FAIL"
        failures += 0 if ok is not False else 1
        print(f"[{mark}] {label}: {detail}")

    report(True, "configuration", f"loaded, fingerprint {settings.config_hash()}")
    sqlite_ready = (
        importlib.util.find_spec("langgraph.checkpoint.sqlite.aio") is not None
        and importlib.util.find_spec("aiosqlite") is not None
    )
    report(
        sqlite_ready,
        "checkpointer",
        "sqlite ready" if sqlite_ready else "install langgraph-checkpoint-sqlite and aiosqlite",
    )

    registry = ModelRegistry(settings.models)
    store = PromptStore(settings.prompts_dir)
    for role in ROLES_IN_USE:
        try:
            store.load(role, registry.spec(role))
            report(True, f"prompt {role}", "found")
        except PromptError as exc:
            report(False, f"prompt {role}", str(exc))
    if settings.agents.explore.mode == "agent":
        try:
            store.load_file("explorer", registry.spec("explorer"), "agent.md")
            report(True, "prompt explorer (agent)", "found")
        except PromptError as exc:
            report(False, "prompt explorer (agent)", str(exc))
    if settings.agents.investigate.mode == "agent":
        try:
            store.load_file("investigator", registry.spec("investigator"), "agent.md")
            report(True, "prompt investigator (agent)", "found")
        except PromptError as exc:
            report(False, "prompt investigator (agent)", str(exc))

    try:
        version = await DockerSandbox(settings.sandbox, artifacts_dir=settings.runs_dir).check()
        report(True, "docker", f"server version {version}")
    except SandboxError as exc:
        report(False, "docker", str(exc))

    distinct: dict[str, Role] = {}
    for role in ROLES:
        distinct.setdefault(registry.describe()[role], role)
    usable: list[Role] = []
    for name, role in distinct.items():
        try:
            registry.get(role)
            report(True, f"model {name}", "client created, API key present")
            usable.append(role)
        except ModelError as exc:
            report(False, f"model {name}", str(exc))

    problem = tracing_problem()
    if problem:
        report(False, "tracing", problem)
    else:
        report(None, "tracing", "on, runs go to LangSmith" if tracing_enabled() else "off")

    require_tools = (
        settings.agents.investigate.mode == "agent" or settings.agents.explore.mode == "agent"
    )
    if live:
        for role in usable:
            await _live_check(registry, role, report, require_tools=require_tools)
    else:
        report(None, "live check", "skipped; run `ata doctor --live` to call each model once")

    print("\nReady." if failures == 0 else f"\n{failures} problem(s) to fix before running.")
    return EXIT_OK if failures == 0 else EXIT_RUN_FAILED


async def _live_check(
    registry: ModelRegistry, role: Role, report: Any, *, require_tools: bool = False
) -> None:
    """One structured answer and one tool call, the two features the agent relies on."""
    name = registry.describe()[role]
    started = time.monotonic()
    try:
        answer = await call_structured(
            registry,
            role,
            Ping,
            system="You are part of a connection check. Follow the instruction exactly.",
            user="Return the word pong and the number 7.",
        )
        ok = answer.value.word.strip().lower() == "pong" and answer.value.number == 7
        report(
            ok,
            f"structured output {name}",
            f"{answer.value.word!r}, {answer.value.number} in {time.monotonic() - started:.1f} s, "
            f"{answer.usage.total_tokens} tokens",
        )
    except Exception as exc:
        report(False, f"structured output {name}", f"{type(exc).__name__}: {str(exc)[:300]}")

    try:
        reply = (
            await registry.get(role).bind_tools([add]).ainvoke("Use the add tool to add 2 and 3.")
        )
        calls = [call["name"] for call in reply.tool_calls]
        works = calls == ["add"]
        report(
            works if require_tools else None,
            f"tool calling {name}",
            "works" if works else f"unexpected reply: {calls}",
        )
    except Exception as exc:
        report(
            False if require_tools else None,
            f"tool calling {name}",
            f"not working yet: {type(exc).__name__}: {str(exc)[:200]}",
        )


if __name__ == "__main__":
    sys.exit(main())
