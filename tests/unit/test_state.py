"""Reducers on their own, then the Phase 0 pieces working together in a real graph."""

import logging
import operator
from pathlib import Path
from typing import Any, TypedDict, cast

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send
from pydantic import BaseModel

from ata.models import ModelRegistry
from ata.prompts import PromptStore
from ata.schemas import (
    AgentRunRecord,
    BehaviorSpec,
    Claim,
    ContextPack,
    CoverageSnapshot,
    EnvInfo,
    ErrorRecord,
    Evidence,
    Finding,
    Frame,
    Gap,
    RepoRef,
    RoleUsage,
    SourceRef,
    TargetRef,
    TestCase,
    TestResult,
)
from ata.settings import Settings
from ata.state import (
    AgentState,
    RunContext,
    add_usage,
    checkpoint_serializer,
    initial_state,
    merge_by_id,
    open_checkpointer,
    total_tokens,
)
from ata.tracing import run_config
from tests.fakes import FakeRepoIndex, FakeSandbox, ScriptedChatModel

REPO = RepoRef(url="https://example.com/acme/widgets.git", commit="abc123")
TARGET = TargetRef.parse("widgets.pricing:apply_discount")


def case(test_id: str, rationale: str = "") -> TestCase:
    return TestCase(
        id=test_id,
        claim_id="c1",
        category="edge",
        oracle="explicit",
        code="def test_x(): ...",
        rationale=rationale,
    )


def test_merge_by_id_tolerates_an_empty_left_side() -> None:
    # LangGraph's first reducer call has nothing on the left.
    assert merge_by_id(None, {"t1": case("t1")}) == {"t1": case("t1")}
    assert merge_by_id({}, {}) == {}
    assert merge_by_id({"t1": case("t1")}, None) == {"t1": case("t1")}


def test_merge_by_id_keeps_both_sides_and_the_newer_value_wins() -> None:
    left = {"t1": case("t1", "old"), "t2": case("t2")}
    merged = merge_by_id(left, {"t1": case("t1", "new"), "t3": case("t3")})
    assert set(merged) == {"t1", "t2", "t3"}
    assert merged["t1"].rationale == "new"
    assert left["t1"].rationale == "old", "the inputs are not mutated"


def test_add_usage_sums_per_role() -> None:
    left = {"test_gen": RoleUsage(input_tokens=100, output_tokens=10, calls=1)}
    right = {
        "test_gen": RoleUsage(input_tokens=50, output_tokens=5, calls=1),
        "verifier": RoleUsage(input_tokens=7, output_tokens=3, calls=1),
    }
    total = add_usage(left, right)
    assert total["test_gen"] == RoleUsage(input_tokens=150, output_tokens=15, calls=2)
    assert total["verifier"].total_tokens == 10
    assert add_usage(None, right) == right
    assert left["test_gen"].calls == 1, "the inputs are not mutated"


def test_initial_state_starts_empty_with_a_deadline_from_the_budget(settings: Settings) -> None:
    state = initial_state(
        REPO, TARGET, settings=settings, user_context="rounds half up", now=1000.0
    )
    assert state["deadline_at"] == 1000.0 + settings.budgets.max_wall_clock_s
    assert state["iteration"] == 0 and state["stop_reason"] is None
    assert state["tests"] == {} and state["findings"] == {} and state["errors"] == []
    assert state["user_context"] == "rounds half up"
    assert total_tokens(state) == 0


class Verdict(BaseModel):
    """What the scripted model returns for each failure."""

    signature: str
    is_bug: bool


class Failure(TypedDict):
    signature: str


async def test_parallel_branches_merge_into_state_through_the_reducers(
    settings: Settings, tmp_path: Path
) -> None:
    """A miniature of triage: fan out one branch per failure, each calls its model
    through the run context, and the reducers combine what the branches return."""
    model = ScriptedChatModel(
        script=[
            Verdict(signature="ValueError@apply_discount", is_bug=True),
            Verdict(signature="KeyError@apply_discount", is_bug=False),
            Verdict(signature="TypeError@apply_discount", is_bug=True),
        ]
    )
    sandbox = FakeSandbox()
    context = RunContext(
        settings=settings,
        models=ModelRegistry.from_models(settings.models, {"verifier": model}),
        prompts=PromptStore(tmp_path),
        sandbox=sandbox,
        repo_index=FakeRepoIndex(),
        artifacts_dir=tmp_path,
        data_token="token",
    )

    def fan_out(state: AgentState) -> list[Send]:
        return [Send("judge", Failure(signature=str(i))) for i in range(3)]

    async def judge(state: Failure, runtime: Runtime[RunContext]) -> dict[str, Any]:
        ctx = runtime.context
        await ctx.sandbox.run_pytest("ata-env:fake", node_ids=[state["signature"]])
        structured = ctx.models.get("verifier").with_structured_output(Verdict, include_raw=True)
        answer = cast(dict[str, Any], await structured.ainvoke("Is this a bug?"))
        verdict, raw = answer["parsed"], answer["raw"]
        usage = raw.usage_metadata
        finding = Finding(
            signature=verdict.signature,
            classification="real_bug" if verdict.is_bug else "incorrect_test",
            root_cause="scripted",
            evidence=(),
            confidence=0.5,
            test_ids=("t1",),
        )
        return {
            "findings": {finding.signature: finding},
            "usage": {
                "verifier": RoleUsage(
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    calls=1,
                )
            },
            "agent_runs": [
                AgentRunRecord(role="verifier", steps=1, tokens=120, probes=0, stopped_by="model")
            ],
        }

    builder = StateGraph(AgentState, context_schema=RunContext)
    builder.add_node("judge", judge)
    builder.add_conditional_edges(START, fan_out, ["judge"])
    builder.add_edge("judge", END)
    graph = builder.compile()

    config = run_config(
        run_id="run-1",
        repo=REPO,
        target=TARGET,
        settings=settings,
        models=context.models,
        recursion_limit=10,
    )
    start = initial_state(REPO, TARGET, settings=settings)
    final = cast(AgentState, await graph.ainvoke(start, config=config, context=context))

    assert set(final["findings"]) == {
        "ValueError@apply_discount",
        "KeyError@apply_discount",
        "TypeError@apply_discount",
    }
    assert final["usage"]["verifier"] == RoleUsage(input_tokens=300, output_tokens=60, calls=3)
    assert total_tokens(final) == 360
    assert len(final["agent_runs"]) == 3
    assert final["tests"] == {}, "keys no branch wrote keep their value"
    assert model.remaining == 0
    assert len(sandbox.calls_to("run_pytest")) == 3
    assert all(call.tool_choice == "any" and call.tools == ("Verdict",) for call in model.calls)


def test_list_keys_use_plain_concatenation() -> None:
    hints = AgentState.__annotations__
    assert hints["agent_runs"].__metadata__ == (operator.add,)
    assert hints["errors"].__metadata__ == (operator.add,)
    assert hints["findings"].__metadata__ == (merge_by_id,)
    assert hints["usage"].__metadata__ == (add_usage,)


async def test_state_survives_a_checkpoint_and_resume(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """Stop a run after its first node, reload it from the checkpoint and finish it.
    Every stored model must come back as the same typed, equal object."""
    quote = Evidence(
        kind="docstring", file="pricing.py", line_start=2, line_end=2, quote="q", grounded=True
    )
    claim = Claim(id="c1", kind="raises", statement="s", evidence=(quote,), strength="strong")
    spec = BehaviorSpec(summary="applies a discount", claims=(claim,))
    finding = Finding(
        signature="Failed@claim:c1",
        classification="real_bug",
        root_cause="line 9 omits check",
        evidence=(quote,),
        confidence=0.95,
        confidence_signals=("all 3 reruns failed the same way (+0.2)",),
        test_ids=("t1",),
        minimal_test="def test_x():\n    assert False\n",
        reruns=("failed", "failed", "failed"),
        verifier_agrees=True,
        fix_suggestion="check < 0",
    )

    async def explore(state: AgentState) -> dict[str, Any]:
        return {
            "spec": spec,
            "tests": {"t1": case("t1")},
            "findings": {finding.signature: finding},
            "usage": {"explorer": RoleUsage(input_tokens=5, output_tokens=1, calls=1)},
        }

    async def generate(state: AgentState) -> dict[str, Any]:
        assert state["spec"] == spec, "the node after the pause sees the restored object"
        assert state["findings"][finding.signature] == finding
        return {"iteration": state["iteration"] + 1}

    builder = StateGraph(AgentState)
    builder.add_node("explore", explore)
    builder.add_node("generate", generate)
    builder.add_edge(START, "explore")
    builder.add_edge("explore", "generate")
    builder.add_edge("generate", END)
    graph = builder.compile(
        checkpointer=InMemorySaver(serde=checkpoint_serializer()), interrupt_before=["generate"]
    )
    config: RunnableConfig = {"configurable": {"thread_id": "run-1"}}

    with caplog.at_level(logging.WARNING):
        await graph.ainvoke(initial_state(REPO, TARGET, settings=settings), config)
        saved = (await graph.aget_state(config)).values
        final = cast(AgentState, await graph.ainvoke(None, config))

    assert saved["spec"] == spec and isinstance(saved["spec"].claims, tuple)
    assert saved["repo"] == REPO and saved["target"] == TARGET
    assert saved["tests"] == {"t1": case("t1")}
    assert final["iteration"] == 1
    assert final["usage"] == {"explorer": RoleUsage(input_tokens=5, output_tokens=1, calls=1)}
    assert "unregistered type" not in caplog.text


async def test_sqlite_checkpointer_persists_every_stored_model_across_connections(
    settings: Settings, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "checkpoints.sqlite"
    quote = Evidence(
        kind="docstring", file="pricing.py", line_start=2, line_end=2, quote="q", grounded=True
    )
    ref = SourceRef(file="pricing.py", line_start=1, line_end=10, reason="target")
    pack = ContextPack(refs=(ref,), token_estimate=42)
    env = EnvInfo(
        image="ata-env:123",
        snapshot_dir=str(tmp_path / "snapshot"),
        python_version="3.13.1",
        baseline_failures=("AssertionError@other.py:test_old",),
        log_path="logs/build.log",
    )
    claim = Claim(id="c1", kind="raises", statement="s", evidence=(quote,), strength="strong")
    spec = BehaviorSpec(summary="applies a discount", claims=(claim,), context_refs=(ref,))
    result = TestResult(
        test_id="t1",
        outcome="failed",
        exc_type="AssertionError",
        message="boom",
        failing_frame=Frame(file="pricing.py", line=9, function="apply_discount"),
        traceback_tail="tb",
        log_path="logs/pytest.log",
    )
    finding = Finding(
        signature="AssertionError@pricing.py:apply_discount",
        classification="real_bug",
        root_cause="line 9 omits check",
        evidence=(quote,),
        confidence=0.95,
        confidence_signals=("reruns (+0.2)",),
        test_ids=("t1",),
        minimal_test="def test_x():\n    assert False\n",
        reruns=("failed", "failed", "failed"),
        verifier_agrees=True,
        fix_suggestion="check < 0",
    )
    coverage = CoverageSnapshot(line_percent=85.0, branch_percent=75.0, missing_lines=(12, 13))
    gap = Gap(kind="uncovered_branch", description="negative price", lines=(12,))
    agent_run = AgentRunRecord(
        role="explorer", steps=3, tokens=450, probes=0, stopped_by="model", transcript_path="t.json"
    )
    error = ErrorRecord(node="explore", error_type="note", message="minor")

    async def step_one(state: AgentState) -> dict[str, Any]:
        return {
            "env": env,
            "spec": spec,
            "context_pack": pack,
            "tests": {"t1": case("t1")},
            "results": {"t1": result},
            "findings": {finding.signature: finding},
            "usage": {"explorer": RoleUsage(input_tokens=10, output_tokens=5, calls=1)},
            "agent_runs": [agent_run],
            "errors": [error],
            "coverage": coverage,
            "gaps": [gap],
        }

    async def step_two(state: AgentState) -> dict[str, Any]:
        assert state["env"] == env
        assert state["spec"] == spec
        assert state["context_pack"] == pack
        assert state["results"]["t1"] == result
        assert state["findings"][finding.signature] == finding
        assert state["coverage"] == coverage
        assert state["gaps"] == [gap]
        assert state["agent_runs"] == [agent_run]
        assert state["errors"] == [error]
        return {"iteration": state["iteration"] + 1}

    builder = StateGraph(AgentState)
    builder.add_node("step_one", step_one)
    builder.add_node("step_two", step_two)
    builder.add_edge(START, "step_one")
    builder.add_edge("step_one", "step_two")
    builder.add_edge("step_two", END)
    config: RunnableConfig = {"configurable": {"thread_id": "run-sqlite"}}

    with caplog.at_level(logging.WARNING):
        async with open_checkpointer(db_path) as saver1:
            graph1 = builder.compile(checkpointer=saver1, interrupt_before=["step_two"])
            await graph1.ainvoke(initial_state(REPO, TARGET, settings=settings), config)

        async with open_checkpointer(db_path) as saver2:
            graph2 = builder.compile(checkpointer=saver2)
            paused = await graph2.aget_state(config)
            assert paused.next == ("step_two",)
            final = cast(AgentState, await graph2.ainvoke(None, config))
            finished = await graph2.aget_state(config)
            assert finished.next == ()

    assert final["iteration"] == 1
    assert final["env"] == env
    assert final["results"]["t1"] == result
    assert "unregistered type" not in caplog.text
