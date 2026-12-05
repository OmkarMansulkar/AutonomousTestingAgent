"""Unit tests for the Phase 4 investigator agent subgraph and mode switch."""

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import Field, PrivateAttr

from ata.models import ModelRegistry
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
    derive_strength,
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


def agent_settings(tmp_path: Path, **investigate_overrides: Any) -> Settings:
    investigate = {"mode": "agent", **investigate_overrides}
    return load_settings(
        DEFAULT_CONFIG,
        env=TEST_ENV,
        overrides={
            "runs_dir": str(tmp_path / "runs"),
            "prompts_dir": str(PROJECT_ROOT / "prompts"),
            "agents": {"investigate": investigate},
        },
    )


def one_bug_explore() -> ExploreOutput:
    cite = EvidenceDraft(
        kind="docstring", file="pricing.py", line_start=7, line_end=7, quote=DOCSTRING_RULE
    )
    return ExploreOutput(
        summary="Reduces a price by a percentage.",
        claims=[
            ClaimDraft(
                kind="raises",
                statement="Raises ValueError when percent is outside 0 to 100.",
                evidence=[cite],
            )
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
    root_cause="Line 9 only rejects percent above 100. Negative percent returns 105.0.",
    evidence=[
        EvidenceDraft(
            kind="docstring", file="pricing.py", line_start=1, line_end=1, quote=DOCSTRING_RULE
        ),
        EvidenceDraft(
            kind="docstring", file="pricing.py", line_start=1, line_end=1, quote="invented quote"
        ),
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


def make_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pricing.py").write_text(PRICING, encoding="utf-8")
    return root


def make_models(
    settings: Settings, investigator_script: list[Any], *, verifier: bool = True
) -> tuple[ModelRegistry, dict[str, ScriptedChatModel]]:
    fakes: dict[str, ScriptedChatModel] = {
        "explorer": ScriptedChatModel(script=[one_bug_explore()]),
        "test_gen": ScriptedChatModel(script=[ONE_FAILING_TEST]),
        "investigator": ScriptedChatModel(script=investigator_script),
        "verifier": ScriptedChatModel(script=[VERIFIER_AGREES] if verifier else []),
        "minimizer": ScriptedChatModel(script=[MINIMIZED] if verifier else []),
        "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])]),
    }
    return ModelRegistry.from_models(settings.models, fakes), fakes  # type: ignore[arg-type]


def make_sandbox(*, extra_probes: list[Any] | None = None) -> FakeSandbox:
    fail = pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)}))
    return FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n"), *(extra_probes or [])],
        pytest_runs=[fail, fail, fail, fail, fail],
    )


async def test_investigator_agent_uses_tools_grounds_probes_and_logs_transcript(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)
    settings = agent_settings(tmp_path)
    investigator_script: list[Any] = [
        tool_call("read_file", "call-read", path="pricing.py", start=1, end=12),
        tool_call(
            "run_probe",
            "call-probe",
            code="from pricing import apply_discount\nprint(apply_discount(100, -5))\n",
        ),
        AIMessage(content="Line 9 omits negative percent; confirmed with probe returning 105.0."),
        BUG_ANALYSIS,
    ]
    models, fakes = make_models(settings, investigator_script)
    sandbox = make_sandbox(extra_probes=[probe_result(exit_code=0, stdout="105.0\n")])

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state

    assert state["stop_reason"] == "converged"
    assert state["errors"] == []
    assert all(fake.remaining == 0 for fake in fakes.values())

    (finding,) = state["findings"].values()
    assert finding.classification == "real_bug"
    assert finding.confidence == 0.95
    assert finding.verifier_agrees is True
    assert finding.minimal_test == MINIMIZED.code

    # Grounded docstring evidence + grounded probe evidence, while invented quote is dropped.
    kinds = [item.kind for item in finding.evidence]
    assert kinds == ["docstring", "probe"]
    assert all(item.grounded for item in finding.evidence)
    probe_item = finding.evidence[1]
    assert probe_item.file is None and "105.0" in probe_item.quote
    assert derive_strength(finding.evidence) == "strong", "probe has strength none"

    # AgentRunRecord stored in state and transcript written on disk.
    (record,) = state["agent_runs"]
    assert record.role == "investigator"
    assert record.steps == 3
    assert record.probes == 1
    assert record.tokens == 480
    assert record.stopped_by == "model"
    assert record.transcript_path is not None
    transcript_path = Path(record.transcript_path)
    assert transcript_path.is_file()
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert transcript["steps"] == 3 and transcript["probes"] == 1
    assert len(transcript["probes_executed"]) == 1
    assert transcript["analysis"]["classification"] == "real_bug"

    # Usage includes 3 agent steps + 1 finalize structured call = 4 calls.
    assert state["usage"]["investigator"] == RoleUsage(input_tokens=400, output_tokens=80, calls=4)

    # Tool outputs containing repository/probe text were wrapped in <data-TOKEN>.
    second_call_messages = fakes["investigator"].calls[1].messages
    tool_msgs = [m for m in second_call_messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "<data-" in str(tool_msgs[0].content) and "</data-" in str(tool_msgs[0].content)

    # Report JSON & Markdown include agent run and sandbox probe evidence.
    report_json = json.loads(result.report_json.read_text(encoding="utf-8"))
    assert len(report_json["agent_runs"]) == 1
    report_md = result.report_markdown.read_text(encoding="utf-8")
    assert "Investigator agent: 1 run, 3 steps, 1 probe" in report_md
    assert "probe at sandbox probe:" in report_md


async def test_investigator_agent_respects_max_steps_cap(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = agent_settings(tmp_path, max_steps=2)
    investigator_script: list[Any] = [
        tool_call("list_dir", "c1", path=""),
        tool_call("read_file", "c2", path="pricing.py", start=1, end=10),
    ]
    models, fakes = make_models(settings, investigator_script, verifier=False)
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[
            pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)}))
        ],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state
    assert fakes["investigator"].remaining == 0
    (record,) = state["agent_runs"]
    assert record.steps == 2 and record.stopped_by == "step_cap"
    assert record.transcript_path is not None and Path(record.transcript_path).is_file()
    (finding,) = state["findings"].values()
    assert finding.classification == "ambiguous_intent"
    assert "step limit" in finding.root_cause


async def test_investigator_agent_respects_max_tokens_cap(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    # Default ScriptedChatModel emits 120 tokens per call (100 in + 20 out).
    settings = agent_settings(tmp_path, max_tokens=200)
    investigator_script: list[Any] = [
        tool_call("list_dir", "c1", path=""),
        AIMessage(content="Ready to conclude."),
    ]
    models, fakes = make_models(settings, investigator_script, verifier=False)
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[
            pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)}))
        ],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state
    assert fakes["investigator"].remaining == 0
    (record,) = state["agent_runs"]
    assert record.steps == 2 and record.tokens == 240 and record.stopped_by == "token_cap"
    (finding,) = state["findings"].values()
    assert finding.classification == "ambiguous_intent"
    assert "token limit" in finding.root_cause


async def test_investigator_agent_respects_max_probes_cap(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = agent_settings(tmp_path, max_probes=2, max_steps=6)
    # Batch 3 probe calls in one turn + another probe on turn 2; only 2 may run in sandbox.
    investigator_script: list[Any] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "run_probe",
                    "args": {"code": "print(1)"},
                    "id": "p1",
                    "type": "tool_call",
                },
                {
                    "name": "run_probe",
                    "args": {"code": "print(2)"},
                    "id": "p2",
                    "type": "tool_call",
                },
                {
                    "name": "run_probe",
                    "args": {"code": "print(3)"},
                    "id": "p3",
                    "type": "tool_call",
                },
            ],
        ),
        tool_call("run_probe", "p4", code="print(4)"),
        AIMessage(content="Done after probes."),
        BUG_ANALYSIS,
    ]
    models, fakes = make_models(settings, investigator_script)
    sandbox = make_sandbox(
        extra_probes=[
            probe_result(stdout="1\n"),
            probe_result(stdout="2\n"),
        ]
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state
    assert fakes["investigator"].remaining == 0
    (record,) = state["agent_runs"]
    assert record.probes == 2 and record.stopped_by == "model"
    # 1 prepare_env probe + 2 investigator probes = 3 total sandbox.run_probe calls.
    assert len(sandbox.calls_to("run_probe")) == 3

    # Verify the blocked probe received the limit-reached message.
    turn2_messages = fakes["investigator"].calls[1].messages
    tool_msgs = [m for m in turn2_messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 3
    assert "Probe limit reached" in str(tool_msgs[2].content)


async def test_investigator_agent_degrades_on_model_and_tool_errors(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = agent_settings(tmp_path)
    investigator_script: list[Any] = [
        tool_call("no_such_tool", "bad1"),
        tool_call("read_file", "bad2", path="missing.py"),
        AIMessage(content="Finished."),
        ConnectionError("finalize failed"),
    ]
    models, _ = make_models(settings, investigator_script, verifier=False)
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[
            pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)}))
        ],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state
    (finding,) = state["findings"].values()
    assert finding.classification == "ambiguous_intent"
    assert any(err.error_type == "ConnectionError" for err in state["errors"])
    assert state["usage"]["investigator"].calls == 3
    assert len(state["agent_runs"]) == 1
    assert state["agent_runs"][0].transcript_path is not None


async def test_investigator_agent_skips_precheck_failures(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = agent_settings(tmp_path)
    broken = "/tmp/ata/tests/test_t001.py:5: in test_negative_percent\n    x()\nE   NameError: name 'x' is not defined"
    models, fakes = make_models(settings, [], verifier=False)
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", broken)}))],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    assert result.state["agent_runs"] == []
    assert fakes["investigator"].calls == []
    (finding,) = result.state["findings"].values()
    assert finding.classification == "incorrect_test"


async def test_investigator_agent_calls_inherit_run_trace(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = agent_settings(tmp_path)
    recorder = RunRecorder()
    _recorder.set(recorder)
    investigator_script: list[Any] = [
        tool_call("read_file", "c1", path="pricing.py", start=1, end=5),
        AIMessage(content="Confirmed."),
        BUG_ANALYSIS,
    ]
    models, _ = make_models(settings, investigator_script)
    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=make_sandbox()
    )

    roots = [item for item in recorder.runs.values() if item["parent"] is None]
    assert len(roots) == 1
    model_calls = [item for item in recorder.runs.values() if item["kind"] == "chat_model"]
    investigator_calls = [
        item for item in model_calls if item["metadata"].get("ata_role") == "investigator"
    ]
    assert len(investigator_calls) == 3
    for run_id, call in recorder.runs.items():
        assert recorder.root_of(run_id) is roots[0]
        assert call["metadata"]["ata_run_id"] == result.run_id
    # Ensure private AgentLoopState chat messages never leak into AgentState.
    assert all(isinstance(r.transcript_path, str) for r in result.state["agent_runs"])


class _SequenceRoutedModel(ScriptedChatModel):
    """Test double routing a sequence of responses per failure branch."""

    sequences: dict[str, list[Any]] = Field(default_factory=dict)
    _cursors: dict[str, int] = PrivateAttr(default_factory=dict)

    def _next_entry(self, messages: list[BaseMessage]) -> Any:
        text = "\n".join(str(m.content) for m in messages)
        for key, items in self.sequences.items():
            if key in text:
                idx = self._cursors.get(key, 0)
                if idx >= len(items):
                    raise AssertionError(f"route {key!r} exhausted at {idx}")
                self._cursors[key] = idx + 1
                return items[idx]
        raise AssertionError(f"no route matched among {sorted(self.sequences)}")


async def test_parallel_agent_branches_merge_agent_runs_and_usage(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = agent_settings(tmp_path)
    two_tests = GeneratedTests(
        tests=[
            ONE_FAILING_TEST.tests[0],
            DraftTest(
                claim_id="c1",
                category="edge",
                oracle="explicit",
                code=(
                    "from pricing import apply_discount\n\n\n"
                    "def test_bad_expectation():\n"
                    "    assert apply_discount(100, 10) == 50\n"
                ),
                rationale="Wrong expectation.",
            ),
        ]
    )
    wrong_test_analysis = FailureAnalysis(
        classification="incorrect_test",
        root_cause="10% off 100 is 90, not 50.",
        evidence=[],
        fix_suggestion=None,
    )
    investigator = _SequenceRoutedModel(
        sequences={
            "test_negative_percent": [AIMessage(content="Bug."), BUG_ANALYSIS],
            "test_bad_expectation": [AIMessage(content="Bad test."), wrong_test_analysis],
        }
    )
    models = ModelRegistry.from_models(
        settings.models,
        {
            "explorer": ScriptedChatModel(script=[one_bug_explore()]),
            "test_gen": ScriptedChatModel(script=[two_tests]),
            "investigator": investigator,
            "verifier": ScriptedChatModel(script=[VERIFIER_AGREES]),
            "minimizer": ScriptedChatModel(script=[MINIMIZED]),
            "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])]),
        },
    )
    initial = pytest_run(
        exit_code=1,
        junit_xml=junit_xml(
            {
                "t001": ("failed", DID_NOT_RAISE),
                "t002": ("failed", "E   assert 90.0 == 50"),
            }
        ),
    )
    rerun = pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)}))
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[initial, rerun, rerun, rerun, rerun],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state
    assert len(state["agent_runs"]) == 2
    assert len({r.transcript_path for r in state["agent_runs"]}) == 2
    assert state["usage"]["investigator"] == RoleUsage(input_tokens=400, output_tokens=80, calls=4)
    classes = sorted(f.classification for f in state["findings"].values())
    assert classes == ["incorrect_test", "real_bug"]
