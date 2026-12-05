"""Phase 8: persistent SQLite checkpointing, run inspection, and resume."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import ata.nodes.generate_tests as generate_tests_node
import ata.nodes.report as report_node
from ata.llm import call_structured as real_call_structured
from ata.models import ModelRegistry
from ata.repo.snapshot import SnapshotError
from ata.runner import ResumeError, inspect_run, list_runs, resume_agent, run_agent
from ata.sandbox.docker import SandboxError
from ata.schemas import (
    ClaimDraft,
    DraftTest,
    EvidenceDraft,
    ExploreOutput,
    FailureAnalysis,
    GapDraft,
    GapOutput,
    GeneratedTests,
    MinimizedTest,
    RoleUsage,
    VerifierOutput,
)
from ata.settings import Settings, load_settings
from ata.state import CHECKPOINT_DB
from tests.conftest import DEFAULT_CONFIG, PROJECT_ROOT, TEST_ENV
from tests.fakes import (
    FakeSandbox,
    RoutedChatModel,
    ScriptedChatModel,
    junit_xml,
    probe_result,
    pytest_run,
)

PRICING = '''"""Price helpers."""


def apply_discount(price: float, percent: float) -> float:
    """Return price reduced by percent.

    Raises ValueError if percent is not between 0 and 100.
    """
    if percent > 100:
        raise ValueError("percent out of range")
    return price * (1 - percent / 100)
'''
DOCSTRING_RULE = "Raises ValueError if percent is not between 0 and 100."
DID_NOT_RAISE = (
    "/tmp/ata/tests/test_t002.py:6: in test_negative_percent\n"
    "    with pytest.raises(ValueError):\n"
    "E   Failed: DID NOT RAISE ValueError"
)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pricing.py").write_text(PRICING, encoding="utf-8")
    return root


@pytest.fixture
def run_settings(tmp_path: Path) -> Settings:
    return load_settings(
        DEFAULT_CONFIG,
        env=TEST_ENV,
        overrides={
            "runs_dir": str(tmp_path / "runs"),
            "prompts_dir": str(PROJECT_ROOT / "prompts"),
        },
    )


def _explore() -> ExploreOutput:
    cite = EvidenceDraft(
        kind="docstring", file="pricing.py", line_start=7, line_end=7, quote=DOCSTRING_RULE
    )
    return ExploreOutput(
        summary="Reduces a price by a percentage.",
        claims=[
            ClaimDraft(kind="returns", statement="Returns the reduced price.", evidence=[cite]),
            ClaimDraft(
                kind="raises",
                statement="Raises ValueError when percent is outside 0 to 100.",
                evidence=[cite],
            ),
        ],
        open_questions=[],
        flagged_text=[],
    )


def _draft(claim_id: str, name: str, body: str) -> DraftTest:
    return DraftTest(
        claim_id=claim_id,
        category="edge",
        oracle="explicit",
        code=f"import pytest\nfrom pricing import apply_discount\n\n\ndef {name}():\n{body}\n",
        rationale=f"{name} checks {claim_id}.",
    )


def _models(
    settings: Settings,
    *,
    explorer: list[Any] | None = None,
    test_gen: list[Any] | None = None,
    investigator: dict[str, Any] | None = None,
    verifier: list[Any] | None = None,
    minimizer: list[Any] | None = None,
    gaps: list[Any] | None = None,
) -> tuple[ModelRegistry, dict[str, ScriptedChatModel]]:
    real_bug = FailureAnalysis(
        classification="real_bug",
        root_cause="Line 9 only rejects percent above 100.",
        evidence=[
            EvidenceDraft(
                kind="docstring", file="pricing.py", line_start=7, line_end=7, quote=DOCSTRING_RULE
            )
        ],
        fix_suggestion="Check `if not 0 <= percent <= 100`.",
    )
    minimized = MinimizedTest(
        code=(
            "import pytest\nfrom pricing import apply_discount\n\n\n"
            "def test_negative_percent():\n    with pytest.raises(ValueError):\n        apply_discount(1, -1)\n"
        ),
        rationale="Shrank inputs.",
    )
    default_tests = GeneratedTests(
        tests=[
            _draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)"),
            _draft(
                "c2",
                "test_negative_percent",
                "    with pytest.raises(ValueError):\n        apply_discount(100, -5)",
            ),
        ]
    )
    fakes: dict[str, ScriptedChatModel] = {
        "explorer": ScriptedChatModel(script=[_explore()] if explorer is None else explorer),
        "test_gen": ScriptedChatModel(script=[default_tests] if test_gen is None else test_gen),
        "investigator": RoutedChatModel(
            routes={"test_negative_percent": real_bug} if investigator is None else investigator
        ),
        "verifier": ScriptedChatModel(
            script=[
                VerifierOutput(
                    agrees=True,
                    classification="real_bug",
                    reason="Docstring requires 0..100.",
                )
            ]
            if verifier is None
            else verifier
        ),
        "minimizer": ScriptedChatModel(script=[minimized] if minimizer is None else minimizer),
        "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])] if gaps is None else gaps),
    }
    return ModelRegistry.from_models(settings.models, fakes), fakes  # type: ignore[arg-type]


def _sandbox(*, extra_pytest: list[Any] | None = None) -> FakeSandbox:
    runs: list[Any] = list(extra_pytest or [])
    runs.extend(
        [
            pytest_run(
                exit_code=1,
                junit_xml=junit_xml({"t001": "passed", "t002": ("failed", DID_NOT_RAISE)}),
            ),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
        ]
    )
    return FakeSandbox(probes=[probe_result(stdout="python 3.13.1\n")], pytest_runs=runs)


class _SimulatedInterrupt(BaseException):
    """Simulates a process kill / abrupt interrupt inside an async step."""


def _interrupt_test_gen(monkeypatch: pytest.MonkeyPatch, *, on_call: int = 1) -> None:
    calls = 0

    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == on_call:
            raise _SimulatedInterrupt("killed")
        return await real_call_structured(*args, **kwargs)

    monkeypatch.setattr(generate_tests_node, "call_structured", wrapped)


async def test_interrupted_run_resumes_from_sqlite_checkpoint_without_replaying_earlier_steps(
    repo: Path, run_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "20261205-000001-interrupted"
    models1, fakes1 = _models(run_settings, test_gen=[])
    sandbox1 = _sandbox()
    _interrupt_test_gen(monkeypatch, on_call=1)

    with pytest.raises(_SimulatedInterrupt):
        await run_agent(
            repo,
            "pricing:apply_discount",
            settings=run_settings,
            models=models1,
            sandbox=sandbox1,
            run_id=run_id,
        )
    monkeypatch.undo()

    status = await inspect_run(run_id, settings=run_settings)
    assert status.status == "interrupted"
    assert status.resumable is True
    assert status.next_nodes == ("generate_tests",)
    assert status.target == "pricing:apply_discount"
    assert len(sandbox1.calls_to("build")) == 1
    assert len(fakes1["explorer"].calls) == 1
    assert not (run_settings.runs_dir / run_id / "report.md").exists()

    # On resume, explorer is not called again and sandbox.build is not called again.
    models2, fakes2 = _models(run_settings, explorer=[])
    sandbox2 = _sandbox()
    resumed = await resume_agent(run_id, settings=run_settings, models=models2, sandbox=sandbox2)

    assert resumed.run_id == run_id
    assert resumed.state["stop_reason"] == "converged"
    assert resumed.state["iteration"] == 1
    assert resumed.state["usage"]["explorer"] == RoleUsage(
        input_tokens=100, output_tokens=20, calls=1
    )
    assert fakes2["explorer"].calls == []
    assert sandbox2.calls_to("build") == []
    assert sandbox2.calls_to("run_probe") == []
    assert len(sandbox2.calls_to("run_pytest")) == 5
    assert resumed.report_markdown.is_file()
    assert resumed.report_json.is_file()
    bugs = [f for f in resumed.state["findings"].values() if f.classification == "real_bug"]
    assert len(bugs) == 1 and bugs[0].confidence == 0.95

    done_status = await inspect_run(run_id, settings=run_settings)
    assert done_status.status == "completed"
    assert done_status.resumable is False
    assert done_status.stop_reason == "converged"


async def test_multi_iteration_run_interrupted_in_iteration_two_preserves_iteration_one_state(
    repo: Path, run_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "20261205-000002-iter2"
    iter1_tests = GeneratedTests(
        tests=[_draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")]
    )
    iter2_tests = GeneratedTests(
        tests=[
            _draft(
                "c2",
                "test_negative_percent",
                "    with pytest.raises(ValueError):\n        apply_discount(100, -5)",
            )
        ]
    )
    gap = GapDraft(
        kind="untested_claim",
        description="Claim c2 (negative percent) has no test yet.",
        lines=[9],
    )
    models1, _ = _models(
        run_settings,
        test_gen=[iter1_tests],
        gaps=[GapOutput(gaps=[gap])],
    )
    sandbox1 = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"}))],
    )
    _interrupt_test_gen(monkeypatch, on_call=2)

    with pytest.raises(_SimulatedInterrupt):
        await run_agent(
            repo,
            "pricing:apply_discount",
            settings=run_settings,
            models=models1,
            sandbox=sandbox1,
            run_id=run_id,
        )
    monkeypatch.undo()

    mid = await inspect_run(run_id, settings=run_settings)
    assert mid.status == "interrupted"
    assert mid.iteration == 1
    assert mid.next_nodes == ("generate_tests",)

    models2, fakes2 = _models(
        run_settings,
        explorer=[],
        test_gen=[iter2_tests],
        gaps=[GapOutput(gaps=[])],
    )
    sandbox2 = FakeSandbox(
        probes=[],
        pytest_runs=[
            pytest_run(
                exit_code=1,
                junit_xml=junit_xml({"t001": "passed", "t002": ("failed", DID_NOT_RAISE)}),
            ),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
        ],
    )
    resumed = await resume_agent(run_id, settings=run_settings, models=models2, sandbox=sandbox2)

    assert resumed.state["stop_reason"] == "converged"
    assert resumed.state["iteration"] == 2
    assert sorted(resumed.state["tests"]) == ["t001", "t002"]
    assert fakes2["explorer"].calls == []
    assert resumed.state["usage"]["test_gen"] == RoleUsage(
        input_tokens=200, output_tokens=40, calls=2
    )
    assert any(f.classification == "real_bug" for f in resumed.state["findings"].values())


async def test_node_failed_run_can_be_resumed_from_the_failed_step(
    repo: Path, run_settings: Settings
) -> None:
    run_id = "20261205-000003-node-failed"
    models1, _ = _models(run_settings)
    broken_sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[SandboxError("docker hiccup")] * 3,
    )
    failed = await run_agent(
        repo,
        "pricing:apply_discount",
        settings=run_settings,
        models=models1,
        sandbox=broken_sandbox,
        run_id=run_id,
    )
    assert failed.state["stop_reason"] == "node_failed"

    status = await inspect_run(run_id, settings=run_settings)
    assert status.status == "node_failed"
    assert status.resumable is True
    assert status.next_nodes == ("run_tests",)

    models2, fakes2 = _models(run_settings, explorer=[], test_gen=[])
    healthy_sandbox = _sandbox()
    resumed = await resume_agent(
        run_id, settings=run_settings, models=models2, sandbox=healthy_sandbox
    )

    assert resumed.state["stop_reason"] == "converged"
    assert fakes2["explorer"].calls == []
    assert fakes2["test_gen"].calls == []
    assert any(f.classification == "real_bug" for f in resumed.state["findings"].values())


async def test_report_crash_resumes_directly_at_report_node(
    repo: Path, run_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "20261205-000004-report-crash"
    models1, _ = _models(run_settings)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(report_node, "write_report", boom)
    with pytest.raises(OSError, match="disk full"):
        await run_agent(
            repo,
            "pricing:apply_discount",
            settings=run_settings,
            models=models1,
            sandbox=_sandbox(),
            run_id=run_id,
        )

    monkeypatch.undo()
    status = await inspect_run(run_id, settings=run_settings)
    assert status.status == "interrupted" and status.next_nodes == ("report",)

    models2, fakes2 = _models(
        run_settings, explorer=[], test_gen=[], investigator={}, verifier=[], minimizer=[], gaps=[]
    )
    resumed = await resume_agent(
        run_id, settings=run_settings, models=models2, sandbox=FakeSandbox()
    )
    assert resumed.state["stop_reason"] == "converged"
    assert resumed.report_markdown.is_file()
    assert all(fake.calls == [] for fake in fakes2.values())


async def test_extend_wall_clock_refreshes_expired_deadline_on_resume(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "20261205-000005-wall"
    short_budget = load_settings(
        DEFAULT_CONFIG,
        env=TEST_ENV,
        overrides={
            "runs_dir": str(tmp_path / "runs"),
            "prompts_dir": str(PROJECT_ROOT / "prompts"),
            "budgets": {"max_wall_clock_s": 0.05},
        },
    )
    models1, _ = _models(short_budget, test_gen=[])
    _interrupt_test_gen(monkeypatch, on_call=1)
    with pytest.raises(_SimulatedInterrupt):
        await run_agent(
            repo,
            "pricing:apply_discount",
            settings=short_budget,
            models=models1,
            sandbox=_sandbox(),
            run_id=run_id,
        )
    monkeypatch.undo()

    await asyncio.sleep(0.08)  # original deadline is now in the past
    longer_budget = short_budget.model_copy(
        update={"budgets": short_budget.budgets.model_copy(update={"max_wall_clock_s": 600.0})}
    )
    models2, _ = _models(longer_budget, explorer=[])
    resumed = await resume_agent(
        run_id,
        settings=longer_budget,
        models=models2,
        sandbox=_sandbox(),
        extend_wall_clock=True,
    )
    assert resumed.state["stop_reason"] == "converged"


async def test_resume_rejects_missing_invalid_or_completed_runs(
    repo: Path, run_settings: Settings
) -> None:
    models, _ = _models(run_settings)
    with pytest.raises(ResumeError, match="run folder not found"):
        await resume_agent(
            "does-not-exist", settings=run_settings, models=models, sandbox=_sandbox()
        )

    with pytest.raises(ResumeError, match="invalid run id"):
        await resume_agent("../escape", settings=run_settings, models=models, sandbox=_sandbox())

    completed_id = "20261205-000006-done"
    await run_agent(
        repo,
        "pricing:apply_discount",
        settings=run_settings,
        models=models,
        sandbox=_sandbox(),
        run_id=completed_id,
    )
    with pytest.raises(ResumeError, match="already finished"):
        await resume_agent(completed_id, settings=run_settings, models=models, sandbox=_sandbox())

    # Remove checkpoint db -> ResumeError; restore empty db & remove snapshot -> SnapshotError
    db_path = run_settings.runs_dir / completed_id / CHECKPOINT_DB
    db_bytes = db_path.read_bytes()
    db_path.unlink()
    with pytest.raises(ResumeError, match="no checkpoint database"):
        await resume_agent(completed_id, settings=run_settings, models=models, sandbox=_sandbox())

    db_path.write_bytes(db_bytes)
    snap_dir = run_settings.runs_dir / completed_id / "snapshot"
    for child in list(snap_dir.rglob("*")):
        if child.is_file():
            child.unlink()
    snap_dir.rmdir()
    with pytest.raises(SnapshotError, match="snapshot folder not found"):
        await resume_agent(completed_id, settings=run_settings, models=models, sandbox=_sandbox())


async def test_list_runs_reports_statuses_newest_first(
    repo: Path, run_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert await list_runs(run_settings) == []

    # 1. Completed run
    models1, _ = _models(run_settings)
    await run_agent(
        repo,
        "pricing:apply_discount",
        settings=run_settings,
        models=models1,
        sandbox=_sandbox(),
        run_id="20261205-000001-done",
    )

    # 2. Interrupted run
    models2, _ = _models(run_settings, test_gen=[])
    _interrupt_test_gen(monkeypatch, on_call=1)
    with pytest.raises(_SimulatedInterrupt):
        await run_agent(
            repo,
            "pricing:apply_discount",
            settings=run_settings,
            models=models2,
            sandbox=_sandbox(),
            run_id="20261205-000002-paused",
        )
    monkeypatch.undo()

    # 3. Legacy folder with only report.json (no sqlite db)
    legacy_dir = run_settings.runs_dir / "20261205-000000-legacy"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "report.json").write_text(
        json.dumps(
            {
                "target": {"module": "pricing", "qualname": "apply_discount"},
                "stop_reason": "converged",
                "iterations": 1,
            }
        ),
        encoding="utf-8",
    )

    runs = await list_runs(run_settings)
    assert [item.run_id for item in runs] == [
        "20261205-000002-paused",
        "20261205-000001-done",
        "20261205-000000-legacy",
    ]
    assert runs[0].status == "interrupted" and runs[0].resumable is True
    assert runs[1].status == "completed" and runs[1].resumable is False
    assert runs[2].status == "completed" and runs[2].target == "pricing:apply_discount"
