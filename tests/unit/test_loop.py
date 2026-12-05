"""Unit tests for the Phase 5 bounded multi-iteration loop, budgets, and gaps role."""

import json
from pathlib import Path
from typing import Any

from ata.graph import RECURSION_LIMIT, recursion_limit
from ata.models import ModelRegistry
from ata.runner import run_agent
from ata.schemas import (
    ClaimDraft,
    EvidenceDraft,
    ExploreOutput,
    GapDraft,
    GapOutput,
    GeneratedTests,
    RoleUsage,
)
from ata.settings import Settings, load_settings
from tests.conftest import DEFAULT_CONFIG, PROJECT_ROOT, TEST_ENV
from tests.fakes import (
    FakeSandbox,
    RoutedChatModel,
    ScriptedChatModel,
    junit_xml,
    probe_result,
    pytest_run,
)
from tests.unit.test_pipeline import (
    DID_NOT_RAISE,
    DOCSTRING_RULE,
    MINIMIZED,
    NOT_SETTLED,
    PRICING,
    REAL_BUG,
    VERIFIER_AGREES,
    WRONG_ROUNDING,
    draft,
)


def loop_settings(tmp_path: Path, **budget_overrides: Any) -> Settings:
    overrides: dict[str, Any] = {
        "runs_dir": str(tmp_path / "runs"),
        "prompts_dir": str(PROJECT_ROOT / "prompts"),
    }
    if budget_overrides:
        overrides["budgets"] = budget_overrides
    return load_settings(DEFAULT_CONFIG, env=TEST_ENV, overrides=overrides)


def make_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pricing.py").write_text(PRICING, encoding="utf-8")
    return root


def two_claims_explore() -> ExploreOutput:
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


def coverage_json(*, executed: list[int], missing: list[int]) -> str:
    return json.dumps(
        {
            "files": {
                "pricing.py": {
                    "executed_lines": executed,
                    "missing_lines": missing,
                    "executed_branches": [[9, 11]],
                    "missing_branches": [[9, 10]] if missing else [],
                }
            }
        }
    )


async def test_multi_iteration_loop_targets_gaps_runs_cumulative_coverage_and_finds_bug(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)
    settings = loop_settings(tmp_path, max_iterations=4)

    iter1_tests = GeneratedTests(
        tests=[draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")]
    )
    iter2_tests = GeneratedTests(
        tests=[
            draft(
                "c2",
                "test_negative_percent",
                "    with pytest.raises(ValueError):\n        apply_discount(100, -5)",
            )
        ]
    )
    iter1_gap = GapOutput(
        gaps=[
            GapDraft(
                kind="untested_claim",
                description="Claim c2 (raises ValueError for negative percent) has no test yet.",
                lines=[9, 10],
            )
        ]
    )

    fakes = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(script=[iter1_tests, iter2_tests]),
        "investigator": RoutedChatModel(routes={"test_negative_percent": REAL_BUG}),
        "verifier": ScriptedChatModel(script=[VERIFIER_AGREES]),
        "minimizer": ScriptedChatModel(script=[MINIMIZED]),
        "gaps": ScriptedChatModel(script=[iter1_gap, GapOutput(gaps=[])]),
    }
    models = ModelRegistry.from_models(settings.models, fakes)  # type: ignore[arg-type]

    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[
            pytest_run(
                exit_code=0,
                junit_xml=junit_xml({"t001": "passed"}),
                coverage_json=coverage_json(executed=[4, 9, 11], missing=[10]),
            ),
            pytest_run(
                exit_code=1,
                junit_xml=junit_xml({"t001": "passed", "t002": ("failed", DID_NOT_RAISE)}),
                coverage_json=coverage_json(executed=[4, 9, 10, 11], missing=[]),
            ),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t002": ("failed", DID_NOT_RAISE)})),
        ],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state

    assert state["stop_reason"] == "converged"
    assert state["iteration"] == 2
    assert state["gaps"] == []
    assert sorted(state["tests"]) == ["t001", "t002"]
    assert state["coverage"] is not None
    assert state["coverage"].line_percent == 100.0
    assert state["coverage"].missing_lines == ()
    assert all(fake.remaining == 0 for name, fake in fakes.items() if name != "investigator")

    # Verify the bug found in iteration 2 was verified and scored.
    (bug,) = state["findings"].values()
    assert bug.classification == "real_bug"
    assert bug.confidence == 0.95
    assert bug.test_ids == ("t002",)

    # Iteration 2 run_tests sent the cumulative suite (t001 + t002) for accurate coverage.
    run_calls = sandbox.calls_to("run_pytest")
    assert sorted(run_calls[0].args["test_files"]) == ["test_t001.py"]
    assert sorted(run_calls[1].args["test_files"]) == ["test_t001.py", "test_t002.py"]

    # Iteration 2 test_gen prompt saw both the gap and earlier test inside data delimiters.
    gen_iter2_user = str(fakes["test_gen"].calls[1].messages[1].content)
    assert "untested_claim" in gen_iter2_user
    assert "test_half" in gen_iter2_user
    # Gaps call saw coverage and existing test summary.
    gaps_iter1_user = str(fakes["gaps"].calls[0].messages[1].content)
    assert "missing_lines: 10" in gaps_iter1_user
    assert "t001" in gaps_iter1_user

    report_json = json.loads(result.report_json.read_text(encoding="utf-8"))
    assert report_json["iterations"] == 2
    assert report_json["gaps"] == []
    assert "across 2 iterations" in result.report_markdown.read_text(encoding="utf-8")


async def test_duplicate_or_empty_follow_up_generation_converges_without_looping(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)
    settings = loop_settings(tmp_path, max_iterations=4)
    first = draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")
    # Iter 2 drafts an exact AST duplicate (with renamed function) -> rejected -> 0 new tests.
    duplicate = first.model_copy(
        update={"code": first.code.replace("test_half", "test_half_duplicate")}
    )

    fakes = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(
            script=[GeneratedTests(tests=[first]), GeneratedTests(tests=[duplicate])]
        ),
        "investigator": RoutedChatModel(routes={}),
        "verifier": ScriptedChatModel(script=[]),
        "minimizer": ScriptedChatModel(script=[]),
        "gaps": ScriptedChatModel(
            script=[
                GapOutput(
                    gaps=[GapDraft(kind="missing_category", description="Add edge test", lines=[])]
                )
            ]
        ),
    }
    models = ModelRegistry.from_models(settings.models, fakes)  # type: ignore[arg-type]
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"}))],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state
    assert state["stop_reason"] == "converged"
    assert state["iteration"] == 2
    assert list(state["tests"]) == ["t001"]
    assert len(sandbox.calls_to("run_pytest")) == 1, "no pytest call when 0 new tests accepted"
    assert fakes["gaps"].remaining == 0, "gaps is not re-called when 0 new tests were added"
    assert any(
        err.error_type == "test_rejected" and "repeats an earlier test" in err.message
        for err in state["errors"]
    )


async def test_max_iterations_budget_stops_run_without_extra_gaps_call(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = loop_settings(tmp_path, max_iterations=2)

    t1 = GeneratedTests(
        tests=[draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")]
    )
    t2 = GeneratedTests(
        tests=[draft("c1", "test_zero", "    assert apply_discount(100, 0) == pytest.approx(100)")]
    )
    fakes = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(script=[t1, t2]),
        "investigator": RoutedChatModel(routes={}),
        "verifier": ScriptedChatModel(script=[]),
        "minimizer": ScriptedChatModel(script=[]),
        "gaps": ScriptedChatModel(
            script=[GapOutput(gaps=[GapDraft(kind="untested_claim", description="c2", lines=[])])]
        ),
    }
    models = ModelRegistry.from_models(settings.models, fakes)  # type: ignore[arg-type]
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[
            pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"})),
            pytest_run(exit_code=0, junit_xml=junit_xml({"t002": "passed"})),
        ],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    assert result.state["stop_reason"] == "max_iterations"
    assert result.state["iteration"] == 2
    assert result.state["gaps"] == []
    assert len(fakes["gaps"].calls) == 1
    assert "iteration limit reached" in result.report_markdown.read_text(encoding="utf-8")


async def test_token_budget_stops_before_or_after_gaps_and_reports_remaining_gaps(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)
    # Each ScriptedChatModel call emits 120 tokens (100 in + 20 out).
    # Iter 1: explorer (120) + test_gen (120) = 240; gaps call adds 120 -> 360 >= 300!
    settings = loop_settings(tmp_path, max_iterations=4, max_tokens=300)
    t1 = GeneratedTests(
        tests=[draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")]
    )
    remaining_gap = GapDraft(
        kind="uncovered_branch", description="Negative percent branch on line 9.", lines=[9, 10]
    )
    fakes = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(script=[t1]),
        "investigator": RoutedChatModel(routes={}),
        "verifier": ScriptedChatModel(script=[]),
        "minimizer": ScriptedChatModel(script=[]),
        "gaps": ScriptedChatModel(script=[GapOutput(gaps=[remaining_gap])]),
    }
    models = ModelRegistry.from_models(settings.models, fakes)  # type: ignore[arg-type]
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"}))],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    assert result.state["stop_reason"] == "token_budget"
    assert result.state["iteration"] == 1
    assert len(result.state["gaps"]) == 1
    assert result.state["gaps"][0].lines == (9, 10)
    report_md = result.report_markdown.read_text(encoding="utf-8")
    assert "token budget used up" in report_md
    assert "## Remaining gaps" in report_md
    assert "lines 9, 10" in report_md

    # When tokens are already >= max_tokens before assess, gaps is not even called.
    tight_settings = loop_settings(tmp_path / "tight", max_iterations=4, max_tokens=200)
    fakes2 = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(script=[t1]),
        "investigator": RoutedChatModel(routes={}),
        "verifier": ScriptedChatModel(script=[]),
        "minimizer": ScriptedChatModel(script=[]),
        "gaps": ScriptedChatModel(script=[]),
    }
    models2 = ModelRegistry.from_models(tight_settings.models, fakes2)  # type: ignore[arg-type]
    sandbox2 = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"}))],
    )
    result2 = await run_agent(
        repo, "pricing:apply_discount", settings=tight_settings, models=models2, sandbox=sandbox2
    )
    assert result2.state["stop_reason"] == "token_budget"
    assert fakes2["gaps"].calls == []


async def test_wall_clock_budget_stops_run(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    # Very small wall-clock budget that has already elapsed by assess.
    settings = loop_settings(tmp_path, max_iterations=4, max_wall_clock_s=0.0001)
    t1 = GeneratedTests(
        tests=[draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")]
    )
    fakes = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(script=[t1]),
        "investigator": RoutedChatModel(routes={}),
        "verifier": ScriptedChatModel(script=[]),
        "minimizer": ScriptedChatModel(script=[]),
        "gaps": ScriptedChatModel(script=[]),
    }
    models = ModelRegistry.from_models(settings.models, fakes)  # type: ignore[arg-type]
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"}))],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    assert result.state["stop_reason"] == "wall_clock"
    assert fakes["gaps"].calls == []


async def test_max_tests_budget_caps_generation_and_stops_run(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = loop_settings(tmp_path, max_iterations=4, max_tests=2)
    t1 = GeneratedTests(
        tests=[draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")]
    )
    # Iter 2 drafts 2 tests, but max_tests=2 allows only 1 more test (t002).
    t2_two_drafts = GeneratedTests(
        tests=[
            draft("c1", "test_zero", "    assert apply_discount(100, 0) == pytest.approx(100)"),
            draft("c1", "test_full", "    assert apply_discount(100, 100) == pytest.approx(0)"),
        ]
    )
    fakes = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(script=[t1, t2_two_drafts]),
        "investigator": RoutedChatModel(routes={}),
        "verifier": ScriptedChatModel(script=[]),
        "minimizer": ScriptedChatModel(script=[]),
        "gaps": ScriptedChatModel(
            script=[
                GapOutput(gaps=[GapDraft(kind="missing_category", description="edge", lines=[])])
            ]
        ),
    }
    models = ModelRegistry.from_models(settings.models, fakes)  # type: ignore[arg-type]
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[
            pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"})),
            pytest_run(exit_code=0, junit_xml=junit_xml({"t002": "passed"})),
        ],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    assert result.state["stop_reason"] == "max_tests"
    assert sorted(result.state["tests"]) == ["t001", "t002"]
    assert result.state["iteration"] == 2
    assert fakes["gaps"].remaining == 0


async def test_gaps_model_error_degrades_gracefully_and_preserves_report(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    settings = loop_settings(tmp_path, max_iterations=4)
    t1 = GeneratedTests(
        tests=[draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")]
    )
    fakes = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(script=[t1]),
        "investigator": RoutedChatModel(routes={}),
        "verifier": ScriptedChatModel(script=[]),
        "minimizer": ScriptedChatModel(script=[]),
        "gaps": ScriptedChatModel(script=[ConnectionError("gaps provider down")]),
    }
    models = ModelRegistry.from_models(settings.models, fakes)  # type: ignore[arg-type]
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"}))],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    assert result.state["stop_reason"] == "converged"
    assert result.state["usage"]["test_gen"] == RoleUsage(
        input_tokens=100, output_tokens=20, calls=1
    )
    assert any(
        err.node == "assess" and err.error_type == "ConnectionError"
        for err in result.state["errors"]
    )
    assert result.report_markdown.is_file()


def test_recursion_limit_scales_with_max_iterations(tmp_path: Path) -> None:
    default_settings = loop_settings(tmp_path)
    assert RECURSION_LIMIT >= 40
    assert recursion_limit(default_settings) == RECURSION_LIMIT
    many_iterations = loop_settings(tmp_path / "many", max_iterations=10)
    assert recursion_limit(many_iterations) == 70


async def test_unanalysed_failure_from_iteration_one_is_triaged_in_iteration_two(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)
    settings = loop_settings(tmp_path, max_iterations=4, max_triage_per_iteration=1)
    # Iter 1 produces 2 distinct failures; limit=1 analyses only the first.
    t1 = GeneratedTests(
        tests=[
            draft(
                "c2",
                "test_negative_percent",
                "    with pytest.raises(ValueError):\n        apply_discount(100, -5)",
            ),
            draft(
                "c1",
                "test_bad_expectation",
                "    assert apply_discount(100, 50) == 99",
            ),
        ]
    )
    t2 = GeneratedTests(
        tests=[draft("c1", "test_half", "    assert apply_discount(100, 50) == pytest.approx(50)")]
    )

    fakes = {
        "explorer": ScriptedChatModel(script=[two_claims_explore()]),
        "test_gen": ScriptedChatModel(script=[t1, t2]),
        "investigator": RoutedChatModel(
            routes={"test_negative_percent": REAL_BUG, "test_bad_expectation": NOT_SETTLED}
        ),
        "verifier": ScriptedChatModel(script=[VERIFIER_AGREES]),
        "minimizer": ScriptedChatModel(script=[MINIMIZED]),
        "gaps": ScriptedChatModel(
            script=[
                GapOutput(
                    gaps=[
                        GapDraft(kind="missing_category", description="Add normal test", lines=[])
                    ]
                ),
                GapOutput(gaps=[]),
            ]
        ),
    }
    models = ModelRegistry.from_models(settings.models, fakes)  # type: ignore[arg-type]
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[
            pytest_run(
                exit_code=1,
                junit_xml=junit_xml(
                    {
                        "t001": ("failed", DID_NOT_RAISE),
                        "t002": ("failed", WRONG_ROUNDING),
                    }
                ),
            ),
            # 3x reruns + minimal verification for t001 in iter 1
            pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)})),
            pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", DID_NOT_RAISE)})),
            # Iter 2 pytest run (t003 passes; t002 gets triaged now)
            pytest_run(exit_code=0, junit_xml=junit_xml({"t003": "passed"})),
        ],
    )

    result = await run_agent(
        repo, "pricing:apply_discount", settings=settings, models=models, sandbox=sandbox
    )
    state = result.state
    assert state["stop_reason"] == "converged"
    assert state["iteration"] == 2
    assert len(state["findings"]) == 2
    assert not [err for err in state["errors"] if err.error_type == "not_analysed"]
