"""Graph state, its reducers, and the run context.

Three kinds of data move through a run, and each has its own home:

* ``AgentState`` is what the graph remembers: inputs, findings and loop control. It is
  checkpointed and traced, so it stays small. Large text lives on disk and state keeps
  the path.
* ``AgentLoopState`` is one agent's private scratchpad: its message history and
  counters. It lives inside that agent's subgraph and never enters ``AgentState``.
* ``RunContext`` holds the run's dependencies: settings, models, sandbox, index. It is
  passed at invocation as ``context=`` and is never checkpointed.

A *reducer* is the function LangGraph calls to combine a node's update with the value
already in state. Without one, the update replaces the value, and two nodes writing the
same key in one step is an error. With one, parallel branches can all write the same
key and their results are merged. Triage fans out one branch per failure, so every key
those branches write (``findings``, ``usage``, ...) carries a reducer.
"""

import operator
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, TypedDict

import aiosqlite
from langchain_core.messages import AnyMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from ata.models import ModelRegistry
from ata.prompts import PromptStore
from ata.repo.index import RepoIndex
from ata.sandbox.base import Sandbox
from ata.schemas import (
    AgentRunRecord,
    BehaviorSpec,
    ContextPack,
    CoverageSnapshot,
    EnvInfo,
    ErrorRecord,
    Finding,
    Gap,
    RepoRef,
    RoleUsage,
    StoppedBy,
    StopReason,
    TargetRef,
    TestCase,
    TestResult,
    stored_models,
)
from ata.settings import Settings


def merge_by_id[T](left: dict[str, T] | None, right: dict[str, T] | None) -> dict[str, T]:
    """Merge two id-keyed dicts; on a shared id the newer value wins.

    LangGraph calls a reducer for the very first write with an empty value on the left,
    not with the graph's input, so both sides are treated as optional.
    """
    return {**(left or {}), **(right or {})}


def add_usage(
    left: dict[str, RoleUsage] | None, right: dict[str, RoleUsage] | None
) -> dict[str, RoleUsage]:
    """Add token counts per role, so parallel branches can each report what they spent."""
    total = dict(left or {})
    for role, usage in (right or {}).items():
        total[role] = total[role] + usage if role in total else usage
    return total


class AgentState(TypedDict):
    # Inputs
    repo: RepoRef
    target: TargetRef
    user_context: str | None

    # Produced once
    env: EnvInfo | None
    spec: BehaviorSpec | None
    context_pack: ContextPack | None

    # Accumulated across iterations and parallel branches
    tests: Annotated[dict[str, TestCase], merge_by_id]
    results: Annotated[dict[str, TestResult], merge_by_id]
    findings: Annotated[dict[str, Finding], merge_by_id]
    usage: Annotated[dict[str, RoleUsage], add_usage]
    agent_runs: Annotated[list[AgentRunRecord], operator.add]
    errors: Annotated[list[ErrorRecord], operator.add]

    # Loop control
    coverage: CoverageSnapshot | None
    gaps: list[Gap]
    iteration: int
    last_assessed_tests: int
    deadline_at: float
    stop_reason: StopReason | None


def initial_state(
    repo: RepoRef,
    target: TargetRef,
    *,
    settings: Settings,
    user_context: str | None = None,
    now: float | None = None,
) -> AgentState:
    """The state a run starts from.

    ``deadline_at`` is wall-clock time (``time.time()``), not a monotonic reading, so it
    still means something if a run is resumed from a checkpoint in another process.
    ``prepare_env`` moves it forward once the image is built, because the build does not
    count against the run's time budget.
    """
    started = time.time() if now is None else now
    return AgentState(
        repo=repo,
        target=target,
        user_context=user_context,
        env=None,
        spec=None,
        context_pack=None,
        tests={},
        results={},
        findings={},
        usage={},
        agent_runs=[],
        errors=[],
        coverage=None,
        gaps=[],
        iteration=0,
        last_assessed_tests=0,
        deadline_at=started + settings.budgets.max_wall_clock_s,
        stop_reason=None,
    )


def total_tokens(state: AgentState) -> int:
    """Input plus output tokens across all roles so far."""
    return sum(usage.total_tokens for usage in state["usage"].values())


CHECKPOINT_DB = "checkpoints.sqlite"


def checkpoint_serializer() -> JsonPlusSerializer:
    """The serializer to give a checkpointer, allowing exactly the models state can hold.

    A *checkpointer* saves state after every step so a run can be resumed. On reload it
    rebuilds Python objects, and LangGraph refuses any type that was not explicitly
    allowed, so the stored models are listed here.
    """
    return JsonPlusSerializer(allowed_msgpack_modules=stored_models())


@asynccontextmanager
async def open_checkpointer(db_path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    """Open the SQLite checkpointer for one run, wired with the state allowlist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(db_path) as conn:
        saver = AsyncSqliteSaver(conn, serde=checkpoint_serializer())
        await saver.setup()
        yield saver


class AgentLoopState(TypedDict):
    """Private state of one agent run (explorer or investigator).

    ``add_messages`` is LangGraph's reducer for chat history: it appends new messages
    and replaces one that reuses an existing id, which is what a tool-calling loop needs.
    The history is discarded when the agent finishes. Only ``result`` and a small
    ``AgentRunRecord`` cross into ``AgentState``.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    tokens: int
    probes: int
    stopped_by: StoppedBy | None
    result: BaseModel | None


@dataclass(frozen=True)
class RunContext:
    """Dependencies of one run, read by nodes and tools as ``runtime.context``.

    Keeping these out of state means checkpoints hold no clients or file handles, and a
    test can run the real graph with a scripted model and a fake sandbox by passing a
    different context.
    """

    settings: Settings
    models: ModelRegistry
    prompts: PromptStore
    sandbox: Sandbox
    repo_index: RepoIndex
    artifacts_dir: Path
    data_token: str
    """A random value, new for every run, used in the delimiters that mark repository
    text inside prompts. Repository text cannot close a delimiter it cannot guess."""
