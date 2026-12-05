"""Unit tests for the Phase 7 explorer agent subgraph and mode switch."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from ata.models import ModelRegistry
from ata.prompts import PromptError
from ata.runner import run_agent
from ata.schemas import (
    ClaimDraft,
    DraftTest,
    EvidenceDraft,
    ExploreOutput,
    FailureAnalysis,
    GapOutput,
    GeneratedTests,
    MinimizedTest,
    RoleUsage,
    VerifierOutput,
)
from ata.settings import Settings, load_settings
from tests.conftest import DEFAULT_CONFIG, PROJECT_ROOT, TEST_ENV
from tests.fakes import (
    FakeSandbox,
    ScriptedChatModel,
    junit_xml,
    probe_result,
    pytest_run,
    tool_call,
)
from tests.unit.test_pipeline import DID_NOT_RAISE, DOCSTRING_RULE, PRICING, RunRecorder, _recorder

SPEC_DOC = "Negative percent must raise ValueError."
README_TEXT = "# Pricing Library\n\nNegative percent must raise ValueError.\n"
EXISTING_TEST = (
    "from pricing import apply_discount\n\n\n"
    "def test_standard_discount():\n"
    "    assert apply_discount(100, 10) == 90\n"
)


def explore_agent_settings(tmp_path: Path, **explore_overrides: Any) -> Settings:
    explore = {"mode": "agent", **explore_overrides}
    return load_settings(
        DEFAULT_CONFIG,
        env=TEST_ENV,
        overrides={
            "runs_dir": str(tmp_path / "runs"),
            "prompts_dir": str(PROJECT_ROOT / "prompts"),
            "agents": {"explore": explore},
        },
    )


def make_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pricing.py").write_text(PRICING, encoding="utf-8")
    (root / "README.md").write_text(README_TEXT, encoding="utf-8")
    tests_dir = root / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_pricing.py").write_text(EXISTING_TEST, encoding="utf-8")
    return root


def _make_explore_output() -> ExploreOutput:
    return ExploreOutput(
        summary="Reduces a price by a percentage and validates the range.",
        claims=[
            ClaimDraft(
                kind="raises",
                statement="Raises ValueError when percent is outside 0 to 100.",
                evidence=[
                    EvidenceDraft(
                        kind="docstring",
                        file="pricing.py",
                        line_start=7,
                        line_end=7,
                        quote=DOCSTRING_RULE,
                    ),
                    EvidenceDraft(
                        kind="docstring",
                        file="README.md",
                        line_start=3,
                        line_end=3,
                        quote="invented quote not in readme",
                    ),
                ],
            ),
            ClaimDraft(
                kind="returns",
                statement="Returns 90 when applying a 10 percent discount to 100.",
                evidence=[
                    EvidenceDraft(
                        kind="existing_test",
                        file="tests/test_pricing.py",
                        line_start=5,
                        line_end=5,
                        quote="assert apply_discount(100, 10) == 90",
                    )
                ],
            ),
        ],
        open_questions=[],
        flagged_text=[],
    )


ONE_FAILING_TEST = GeneratedTests(
    tests=[
        DraftTest(
            claim_id="c1",
            category="edge",
            oracle="explicit",
            code=(
                "import pytest\n"
                "from pricing import apply_discount\n\n\n"
                "def test_negative_percent():\n"
                "    with pytest.raises(ValueError):\n"
                "        apply_discount(100, -5)\n"
            ),
            rationale="Negative percent should raise ValueError.",
        )
    ]
)
BUG_ANALYSIS = FailureAnalysis(
    classification="real_bug",
    root_cause="Line 9 only rejects percent above 100.",
    evidence=[
        EvidenceDraft(
            kind="docstring", file="pricing.py", line_start=7, line_end=7, quote=DOCSTRING_RULE
        )
    ],
    fix_suggestion="Check `if not 0 <= percent <= 100`.",
)
VERIFIER_AGREES = VerifierOutput(
    agrees=True,
    classification="real_bug",
    reason="Docstring requires percent between 0 and 100.",
)
MINIMIZED = MinimizedTest(
    code=(
        "import pytest\n"
        "from pricing import apply_discount\n\n\n"
        "def test_negative_percent():\n"
        "    with pytest.raises(ValueError):\n"
        "        apply_discount(1, -1)\n"
    ),
    rationale="Minimised inputs.",
)


def make_models(
    settings: Settings, explorer_script: list[Any], *, has_bug: bool = True
) -> tuple[ModelRegistry, dict[str, ScriptedChatModel]]:
    fakes: dict[str, ScriptedChatModel] = {
        "explorer": ScriptedChatModel(script=explorer_script),
        "test_gen": ScriptedChatModel(script=[ONE_FAILING_TEST] if has_bug else []),
        "investigator": ScriptedChatModel(script=[BUG_ANALYSIS] if has_bug else []),
        "verifier": ScriptedChatModel(script=[VERIFIER_AGREES] if has_bug else []),
        "minimizer": ScriptedChatModel(script=[MINIMIZED] if has_bug else []),
        "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])] if has_bug else []),
    }
    return ModelRegistry.from_models(settings.models, fakes), fakes  # type: ignore[arg-type]


def make_sandbox(*, has_bug: bool = True) -> FakeSandbox:
    if not has_bug:
        return FakeSandbox(probes=[probe_result(stdout="python 3.13.1\n")])
    fail = pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)}))
    return FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[fail, fail, fail, fail, fail],
    )


async def test_explorer_agent_uses_repo_tools_grounds_evidence_and_logs_transcript(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)
    settings = explore_agent_settings(tmp_path)
    explorer_script: list[Any] = [
        tool_call("list_dir", "c1", path=""),
        tool_call("find_tests", "c2", symbol="apply_discount"),
        tool_call("read_file", "c3", path="tests/test_pricing.py", start=1, end=10),
        AIMessage(content="Gathered docstring and existing test evidence."),
        _make_explore_output(),
    ]
    models, fakes = make_models(settings, explorer_script)

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=make_sandbox()
    )
    state = result.state

    assert state["stop_reason"] == "converged"
    assert state["errors"] == []
    assert all(fake.remaining == 0 for fake in fakes.values())

    # Explorer only receives the 6 read-only repository tools, never run_probe.
    first_call = fakes["explorer"].calls[0]
    assert set(first_call.tools) == {
        "list_dir",
        "read_file",
        "search_code",
        "find_definition",
        "find_callers",
        "find_tests",
    }

    # Tool outputs are wrapped in <data-TOKEN>.
    second_call_msgs = fakes["explorer"].calls[1].messages
    tool_msgs = [m for m in second_call_msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "<data-" in str(tool_msgs[0].content) and "</data-" in str(tool_msgs[0].content)

    # Evidence grounding: real quotes grounded, invented quote ungrounded.
    spec = state["spec"]
    assert spec is not None and len(spec.claims) == 2
    c1_ev = spec.claims[0].evidence
    assert c1_ev[0].grounded is True and c1_ev[0].kind == "docstring"
    assert c1_ev[1].grounded is False
    assert spec.claims[0].strength == "strong"
    assert spec.claims[1].evidence[0].grounded is True

    # ContextPack tracks the target plus files read via tools.
    pack = state["context_pack"]
    assert pack is not None
    assert [(ref.file, ref.reason) for ref in pack.refs] == [
        ("pricing.py", "target"),
        ("tests/test_pricing.py", "read_file"),
    ]
    assert pack.token_estimate > 0
    assert spec.context_refs == pack.refs

    # AgentRunRecord stored and transcript persisted on disk.
    (record,) = state["agent_runs"]
    assert record.role == "explorer"
    assert record.steps == 4
    assert record.probes == 0
    assert record.tokens == 600
    assert record.stopped_by == "model"
    assert record.transcript_path is not None
    transcript_path = Path(record.transcript_path)
    assert transcript_path.is_file()
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert transcript["role"] == "explorer"
    assert transcript["steps"] == 4 and transcript["probes"] == 0
    assert transcript["output"]["summary"] == spec.summary

    # Usage includes 4 agent steps + 1 finalize call = 5 calls.
    assert state["usage"]["explorer"] == RoleUsage(input_tokens=500, output_tokens=100, calls=5)

    # Report renders Explorer agent summary line.
    report_json = json.loads(result.report_json.read_text(encoding="utf-8"))
    assert len(report_json["agent_runs"]) == 1
    report_md = result.report_markdown.read_text(encoding="utf-8")
    assert "Explorer agent: 1 run, 4 steps" in report_md


async def test_explorer_agent_respects_max_steps_cap(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = explore_agent_settings(tmp_path, max_steps=2)
    explorer_script: list[Any] = [
        tool_call("list_dir", "c1", path=""),
        tool_call("read_file", "c2", path="README.md", start=1, end=5),
    ]
    models, fakes = make_models(settings, explorer_script, has_bug=False)

    result = await run_agent(
        repo,
        "pricing:apply_discount",
        settings=settings,
        models=models,
        sandbox=make_sandbox(has_bug=False),
    )
    state = result.state

    assert fakes["explorer"].remaining == 0
    # Step 1 received the 1-step-left notice before step 2.
    step2_tool_msgs = [m for m in fakes["explorer"].calls[1].messages if isinstance(m, ToolMessage)]
    assert "Step limit notice" in str(step2_tool_msgs[0].content)

    (record,) = state["agent_runs"]
    assert record.role == "explorer"
    assert record.steps == 2 and record.stopped_by == "step_cap"
    assert record.transcript_path is not None and Path(record.transcript_path).is_file()
    assert state["spec"] is not None and state["spec"].claims == ()
    assert any(err.node == "explore" and err.error_type == "step_cap" for err in state["errors"])
    assert state["stop_reason"] == "converged"


async def test_explorer_agent_respects_max_tokens_cap(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    # Default ScriptedChatModel emits 120 tokens per call (100 in + 20 out).
    settings = explore_agent_settings(tmp_path, max_tokens=200)
    explorer_script: list[Any] = [
        tool_call("list_dir", "c1", path=""),
        AIMessage(content="Ready to conclude."),
    ]
    models, fakes = make_models(settings, explorer_script, has_bug=False)

    result = await run_agent(
        repo,
        "pricing:apply_discount",
        settings=settings,
        models=models,
        sandbox=make_sandbox(has_bug=False),
    )
    state = result.state

    assert fakes["explorer"].remaining == 0
    (record,) = state["agent_runs"]
    assert record.steps == 2 and record.tokens == 240 and record.stopped_by == "token_cap"
    assert state["spec"] is not None and state["spec"].claims == ()
    assert any(err.node == "explore" and err.error_type == "token_cap" for err in state["errors"])


async def test_explorer_agent_degrades_on_model_and_tool_errors(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = explore_agent_settings(tmp_path)
    explorer_script: list[Any] = [
        tool_call("no_such_tool", "bad1"),
        tool_call("read_file", "bad2", path="missing.py"),
        AIMessage(content="Finished."),
        ConnectionError("finalize failed"),
    ]
    models, _ = make_models(settings, explorer_script, has_bug=False)

    result = await run_agent(
        repo,
        "pricing:apply_discount",
        settings=settings,
        models=models,
        sandbox=make_sandbox(has_bug=False),
    )
    state = result.state

    assert state["spec"] is not None and state["spec"].claims == ()
    assert any(
        err.node == "explore" and err.error_type == "ConnectionError" for err in state["errors"]
    )
    assert state["usage"]["explorer"].calls == 3
    assert len(state["agent_runs"]) == 1
    assert state["agent_runs"][0].transcript_path is not None


async def test_explorer_agent_retries_once_on_provider_output_parse_error(tmp_path: Path) -> None:
    class BadRequestError(RuntimeError):
        pass

    repo = make_repo(tmp_path)
    settings = explore_agent_settings(tmp_path)
    explorer_script: list[Any] = [
        BadRequestError("Error code: 400 - {'code': 'output_parse_failed'}"),
        tool_call("read_file", "c1", path="tests/test_pricing.py", start=1, end=5),
        AIMessage(content="Observed test."),
        _make_explore_output(),
    ]
    models, fakes = make_models(settings, explorer_script)

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=make_sandbox()
    )
    assert result.state["stop_reason"] == "converged"
    assert result.state["errors"] == []
    assert fakes["explorer"].remaining == 0
    assert result.state["spec"] is not None and len(result.state["spec"].claims) == 2


async def test_explorer_agent_calls_inherit_run_trace(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = explore_agent_settings(tmp_path)
    recorder = RunRecorder()
    _recorder.set(recorder)
    explorer_script: list[Any] = [
        tool_call("find_definition", "c1", symbol="apply_discount"),
        AIMessage(content="Confirmed."),
        _make_explore_output(),
    ]
    models, _ = make_models(settings, explorer_script)
    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=make_sandbox()
    )

    roots = [item for item in recorder.runs.values() if item["parent"] is None]
    assert len(roots) == 1
    model_calls = [item for item in recorder.runs.values() if item["kind"] == "chat_model"]
    explorer_calls = [
        item for item in model_calls if item["metadata"].get("ata_role") == "explorer"
    ]
    assert len(explorer_calls) == 3
    for run_id, call in recorder.runs.items():
        assert recorder.root_of(run_id) is roots[0]
        assert call["metadata"]["ata_run_id"] == result.run_id


async def test_explorer_fixed_baseline_uses_seed_context_with_single_call(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = load_settings(
        DEFAULT_CONFIG,
        env=TEST_ENV,
        overrides={
            "runs_dir": str(tmp_path / "runs"),
            "prompts_dir": str(PROJECT_ROOT / "prompts"),
            "agents": {"explore": {"mode": "fixed"}},
        },
    )
    models, fakes = make_models(settings, [_make_explore_output()])
    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=make_sandbox()
    )
    state = result.state
    assert state["agent_runs"] == []
    assert state["usage"]["explorer"].calls == 1
    assert len(fakes["explorer"].calls) == 1
    pack = state["context_pack"]
    assert pack is not None
    assert any(ref.reason == "existing_test" for ref in pack.refs)


async def test_explorer_agent_missing_agent_prompt_stops_before_snapshot(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    prompts_dir = tmp_path / "prompts"
    shutil.copytree(PROJECT_ROOT / "prompts", prompts_dir)
    (prompts_dir / "explorer" / "agent.md").unlink()

    settings = load_settings(
        DEFAULT_CONFIG,
        env=TEST_ENV,
        overrides={
            "runs_dir": str(tmp_path / "runs"),
            "prompts_dir": str(prompts_dir),
            "agents": {"explore": {"mode": "agent"}},
        },
    )
    models, _ = make_models(settings, [], has_bug=False)
    sandbox = make_sandbox(has_bug=False)
    with pytest.raises(PromptError, match=r"explorer.*agent\.md"):
        await run_agent(
            repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
        )
    assert sandbox.calls == []
    assert not settings.runs_dir.exists()
