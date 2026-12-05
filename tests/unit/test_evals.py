"""Unit tests for Phase 2 evaluation: LangSmith dataset sync, evaluators, and comparison."""

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from evals.cases import load_cases, materialise
from evals.compare import (
    compare_variants,
    format_comparison,
    parse_variant,
    resolve_variant_settings,
)
from evals.evaluators import (
    evaluate_bug_detection,
    evaluate_efficiency,
    evaluate_groundedness,
    summarize_experiment,
)
from evals.langsmith_dataset import (
    DEFAULT_DATASET_NAME,
    case_example_payload,
    local_examples,
    sync_dataset,
)
from evals.run_cases import outcome_to_eval_output, run_experiment
from langchain_core.messages import AIMessage
from langsmith.schemas import Dataset, Example, Run

from ata.models import ModelRegistry
from ata.runner import RunResult
from ata.schemas import (
    ClaimDraft,
    DraftTest,
    Evidence,
    EvidenceDraft,
    ExploreOutput,
    FailureAnalysis,
    Finding,
    GapOutput,
    GeneratedTests,
    MinimizedTest,
    RepoRef,
    TargetRef,
    TestCase,
    TestResult,
    VerifierOutput,
)
from ata.settings import Settings, load_settings
from ata.state import initial_state
from tests.conftest import DEFAULT_CONFIG, PROJECT_ROOT, TEST_ENV
from tests.fakes import (
    FakeSandbox,
    RoutedChatModel,
    ScriptedChatModel,
    junit_xml,
    probe_result,
    pytest_run,
    tool_call,
)


class FakeLangSmithClient:
    """In-memory subset of ``langsmith.Client`` used by ``sync_dataset``."""

    def __init__(self) -> None:
        self.datasets: dict[str, Dataset] = {}
        self.examples: dict[uuid.UUID, Example] = {}

    def has_dataset(self, *, dataset_name: str | None = None, dataset_id: Any = None) -> bool:
        return dataset_name in self.datasets

    def read_dataset(self, *, dataset_name: str | None = None, dataset_id: Any = None) -> Dataset:
        assert dataset_name is not None
        return self.datasets[dataset_name]

    def create_dataset(
        self, dataset_name: str, *, description: str | None = None, **kwargs: Any
    ) -> Dataset:
        dataset = Dataset(
            id=uuid.uuid4(),
            name=dataset_name,
            description=description,
            created_at=datetime.now(UTC),
        )
        self.datasets[dataset_name] = dataset
        return dataset

    def list_examples(self, *, dataset_id: Any = None, **kwargs: Any) -> list[Example]:
        return [ex for ex in self.examples.values() if ex.dataset_id == dataset_id]

    def create_examples(self, *, dataset_id: Any = None, examples: list[dict[str, Any]]) -> None:
        for item in examples:
            ex_id = item.get("id") or uuid.uuid4()
            self.examples[ex_id] = Example(
                id=ex_id,
                dataset_id=dataset_id,
                inputs=item["inputs"],
                outputs=item.get("outputs"),
                metadata=item.get("metadata"),
                created_at=datetime.now(UTC),
            )

    def update_example(
        self,
        example_id: uuid.UUID,
        *,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        current = self.examples[example_id]
        self.examples[example_id] = Example(
            id=current.id,
            dataset_id=current.dataset_id,
            inputs=inputs if inputs is not None else current.inputs,
            outputs=outputs if outputs is not None else current.outputs,
            metadata=metadata if metadata is not None else current.metadata,
            created_at=current.created_at,
        )


def _dummy_run(outputs: dict[str, Any] | None) -> Run:
    now = datetime.now(UTC)
    return Run(
        id=uuid.uuid4(),
        name="target",
        run_type="chain",
        inputs={},
        outputs=outputs,
        start_time=now,
        trace_id=uuid.uuid4(),
    )


def _dummy_example(*, has_bug: bool = True) -> Example:
    return Example(
        id=uuid.uuid4(),
        dataset_id=uuid.uuid4(),
        inputs={"case_id": "median_even" if has_bug else "clamp_clean"},
        outputs={"has_bug": has_bug},
        created_at=datetime.now(UTC),
    )


def test_load_cases_and_materialise_keeps_reference_hidden(tmp_path: Path) -> None:
    cases = load_cases()
    assert len(cases) == 6
    assert len([c for c in cases if c.has_bug]) == 5
    assert len([c for c in cases if not c.has_bug]) == 1

    (median,) = load_cases(["median_even"])
    repo = materialise(median, "under_test", tmp_path / "under_test")
    assert sorted(p.name for p in repo.iterdir()) == ["stats.py"]
    assert "return ordered[middle]\n" in (repo / "stats.py").read_text(encoding="utf-8")

    with pytest.raises(SystemExit, match="unknown case"):
        load_cases(["does_not_exist"])


def test_case_example_payload_is_neutral_and_sync_is_idempotent() -> None:
    cases = load_cases()
    for case in cases:
        payload = case_example_payload(case)
        assert set(payload["inputs"]) == {"case_id", "module", "target"}
        assert "witness" not in payload["inputs"]
        assert "description" not in payload["inputs"]
        assert payload["outputs"]["has_bug"] == case.has_bug

    client: Any = FakeLangSmithClient()
    first = sync_dataset(client, cases, dataset_name=DEFAULT_DATASET_NAME)
    assert (first.created, first.updated, first.unchanged) == (6, 0, 0)

    second = sync_dataset(client, cases, dataset_name=DEFAULT_DATASET_NAME)
    assert (second.created, second.updated, second.unchanged) == (0, 0, 6)

    # Server-added metadata keys do not trigger spurious updates.
    some_id = next(iter(client.examples))
    existing = client.examples[some_id]
    client.update_example(some_id, metadata={**(existing.metadata or {}), "split": "base"})
    third = sync_dataset(client, cases, dataset_name=DEFAULT_DATASET_NAME)
    assert (third.created, third.updated, third.unchanged) == (0, 0, 6)

    # Changing outputs updates only that example.
    client.update_example(some_id, outputs={"has_bug": "stale"})
    fourth = sync_dataset(client, cases, dataset_name=DEFAULT_DATASET_NAME)
    assert (fourth.created, fourth.updated, fourth.unchanged) == (0, 1, 5)


def test_local_examples_build_stable_ids() -> None:
    cases = load_cases(["median_even", "clamp_clean"])
    first = local_examples(cases)
    second = local_examples(cases)
    assert [e.id for e in first] == [e.id for e in second]
    assert [e.inputs["case_id"] for e in first if e.inputs] == ["clamp_clean", "median_even"]


def test_evaluators_score_bug_detection_groundedness_and_summary() -> None:
    buggy_ex = _dummy_example(has_bug=True)
    buggy_run = _dummy_run(
        {
            "has_bug": True,
            "found": True,
            "false_reports": 0,
            "confirmed_test_ids": ["t001"],
            "bugs_count": 1,
            "grounded_bugs": 1,
            "stop_reason": "converged",
            "total_tokens": 500,
            "tests_generated": 3,
            "iterations": 1,
            "seconds": 1.5,
        }
    )
    clean_ex = _dummy_example(has_bug=False)
    clean_false_run = _dummy_run(
        {
            "has_bug": False,
            "found": False,
            "false_reports": 1,
            "confirmed_test_ids": [],
            "bugs_count": 1,
            "grounded_bugs": 0,
            "stop_reason": "converged",
            "total_tokens": 300,
            "tests_generated": 2,
            "iterations": 1,
            "seconds": 1.0,
        }
    )

    bug_scores = {r.key: r.score for r in evaluate_bug_detection(buggy_run, buggy_ex)["results"]}
    assert bug_scores == {"bug_found": 1.0, "no_false_reports": 1.0, "false_reports": 0}

    clean_scores = {
        r.key: r.score for r in evaluate_bug_detection(clean_false_run, clean_ex)["results"]
    }
    assert "bug_found" not in clean_scores
    assert clean_scores == {"no_false_reports": 0.0, "false_reports": 1}

    assert evaluate_groundedness(buggy_run, buggy_ex).score == 1.0
    assert evaluate_groundedness(clean_false_run, clean_ex).score == 0.0

    eff = {r.key: r.score for r in evaluate_efficiency(buggy_run, buggy_ex)["results"]}
    assert eff == {
        "clean_stop": 1.0,
        "total_tokens": 500,
        "tests_generated": 3,
        "iterations": 1,
        "duration_s": 1.5,
    }

    summary = {
        r.key: r.score
        for r in summarize_experiment([buggy_run, clean_false_run], [buggy_ex, clean_ex])["results"]
    }
    assert summary == {
        "seeded_bug_recall": 1.0,
        "total_false_reports": 1,
        "clean_case_pass_rate": 0.0,
        "grounded_evidence_rate": 0.5,
        "total_tokens": 800,
        "total_duration_s": 2.5,
    }


def _median_cite() -> EvidenceDraft:
    rule = "For an even\n    number it is the mean of the two middle values."
    return EvidenceDraft(kind="docstring", file="stats.py", line_start=7, line_end=8, quote=rule)


def _median_explore() -> ExploreOutput:
    return ExploreOutput(
        summary="Returns the median of a list of numbers.",
        claims=[
            ClaimDraft(
                kind="returns",
                statement="For an even number of values, returns the mean of the two middle values.",
                evidence=[_median_cite()],
            )
        ],
        open_questions=[],
        flagged_text=[],
    )


def _median_models(settings: Settings) -> ModelRegistry:
    explore = _median_explore()
    cite = _median_cite()
    tests = GeneratedTests(
        tests=[
            DraftTest(
                claim_id="c1",
                category="normal",
                oracle="explicit",
                code="from stats import median\n\n\ndef test_even():\n    assert median([1, 2, 3, 4]) == 2.5\n",
                rationale="Even count returns mean.",
            )
        ]
    )
    bug = FailureAnalysis(
        classification="real_bug",
        root_cause="Line 17 returns the upper middle value.",
        evidence=[cite],
        fix_suggestion="Return (ordered[middle - 1] + ordered[middle]) / 2.",
    )
    verdict = VerifierOutput(
        agrees=True,
        classification="real_bug",
        reason="Docstring requires mean of middle two values and line 17 returns upper middle.",
    )
    minimal = MinimizedTest(
        code="from stats import median\n\n\ndef test_even():\n    assert median([1, 2]) == 1.5\n",
        rationale="Reduced to 2-element list.",
    )
    return ModelRegistry.from_models(
        settings.models,
        {
            "explorer": ScriptedChatModel(script=[explore]),
            "test_gen": ScriptedChatModel(script=[tests]),
            "investigator": RoutedChatModel(routes={"test_even": bug}),
            "verifier": ScriptedChatModel(script=[verdict]),
            "minimizer": ScriptedChatModel(script=[minimal]),
            "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])]),
        },
    )


def _median_sandbox() -> FakeSandbox:
    fail = pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", "E   assert 3 == 2.5")}))
    return FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[
            fail,  # initial run_tests
            fail,  # rerun 1
            fail,  # rerun 2
            fail,  # rerun 3
            fail,  # minimised test verification
            pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"})),  # passes_on_fixed
        ],
    )


async def test_run_experiment_offline_runs_aevaluate_and_scores_case(tmp_path: Path) -> None:
    run_settings = load_settings(
        DEFAULT_CONFIG,
        env=TEST_ENV,
        overrides={
            "runs_dir": str(tmp_path / "runs"),
            "prompts_dir": str(PROJECT_ROOT / "prompts"),
        },
    )
    cases = load_cases(["median_even"])
    exp = await run_experiment(
        cases,
        run_settings,
        models=_median_models(run_settings),
        sandbox=_median_sandbox(),
        local=True,
        work_dir=tmp_path / "work",
    )
    assert exp.uploaded is False
    assert len(exp.outcomes) == 1
    assert exp.outcomes[0].found is True
    assert exp.outcomes[0].false_reports == 0
    assert exp.summary_scores["seeded_bug_recall"] == 1.0
    assert exp.summary_scores["total_false_reports"] == 0.0
    assert exp.summary_scores["grounded_evidence_rate"] == 1.0


def test_parse_variant_and_cross_provider_override(tmp_path: Path) -> None:
    cfg = parse_variant("groq=config/groq.yaml")
    assert cfg.label == "groq" and cfg.config_path == Path("config/groq.yaml")

    ollama = parse_variant("local=ollama:llama3.1:8b")
    assert (ollama.label, ollama.provider, ollama.model) == ("local", "ollama", "llama3.1:8b")

    simple = parse_variant("gpt-6-luna")
    assert (simple.label, simple.provider, simple.model) == ("gpt-6-luna", None, "gpt-6-luna")

    # Switching provider from default.yaml clears OpenAI-only extra.use_responses_api.
    resolved = resolve_variant_settings(
        parse_variant("anth=anthropic:claude-sonnet"),
        base_config=DEFAULT_CONFIG,
        env=TEST_ENV,
    )
    assert resolved.models.default.provider == "anthropic"
    assert resolved.models.default.model == "claude-sonnet"
    assert resolved.models.default.extra == {}


async def test_compare_variants_runs_two_models_side_by_side(tmp_path: Path) -> None:
    base_cfg = tmp_path / "base.yaml"
    base_text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    base_text = base_text.replace(
        "prompts_dir: prompts", f"prompts_dir: {(PROJECT_ROOT / 'prompts').as_posix()}"
    )
    base_text = base_text.replace("runs_dir: runs", f"runs_dir: {(tmp_path / 'runs').as_posix()}")
    base_cfg.write_text(base_text, encoding="utf-8")

    v1 = parse_variant("strong=model-a")
    v2 = parse_variant("cheap=model-b")
    s1 = resolve_variant_settings(v1, base_config=base_cfg, env=TEST_ENV)
    s2 = resolve_variant_settings(v2, base_config=base_cfg, env=TEST_ENV)

    # Variant 2 fails to find the bug (passes on buggy code? no, wrong expectation -> 1 false report)
    wrong_tests = GeneratedTests(
        tests=[
            DraftTest(
                claim_id="c1",
                category="normal",
                oracle="explicit",
                code="from stats import median\n\n\ndef test_wrong():\n    assert median([1, 2, 3, 4]) == 99\n",
                rationale="Wrong expectation.",
            )
        ]
    )
    wrong_bug = FailureAnalysis(
        classification="real_bug",
        root_cause="Bad report.",
        evidence=[],
        fix_suggestion="None.",
    )
    wrong_verdict = VerifierOutput(
        agrees=True,
        classification="real_bug",
        reason="Wrongly agreed.",
    )
    wrong_minimal = MinimizedTest(
        code="from stats import median\n\n\ndef test_wrong():\n    assert median([1, 2]) == 99\n",
        rationale="Smaller.",
    )
    models_v2 = ModelRegistry.from_models(
        s2.models,
        {
            "explorer": ScriptedChatModel(script=[_median_explore()]),
            "test_gen": ScriptedChatModel(script=[wrong_tests]),
            "investigator": RoutedChatModel(routes={"test_wrong": wrong_bug}),
            "verifier": ScriptedChatModel(script=[wrong_verdict]),
            "minimizer": ScriptedChatModel(script=[wrong_minimal]),
            "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])]),
        },
    )

    fail_v1 = pytest_run(
        exit_code=1, junit_xml=junit_xml({"t001": ("failed", "E   assert 3 == 2.5")})
    )
    fail_v2 = pytest_run(
        exit_code=1, junit_xml=junit_xml({"t001": ("failed", "E   assert 3 == 99")})
    )
    sandbox = FakeSandbox(
        probes=[
            probe_result(stdout="python 3.13.1\n"),
            probe_result(stdout="python 3.13.1\n"),
        ],
        pytest_runs=[
            fail_v1,
            fail_v1,
            fail_v1,
            fail_v1,
            fail_v1,
            pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"})),
            fail_v2,
            fail_v2,
            fail_v2,
            fail_v2,
            fail_v2,
            pytest_run(
                exit_code=1,
                junit_xml=junit_xml({"t001": ("failed", "E   assert 2.5 == 99")}),
            ),
        ],
    )

    comparison = await compare_variants(
        [v1, v2],
        load_cases(["median_even"]),
        base_config=base_cfg,
        env=TEST_ENV,
        models_by_label={"strong": _median_models(s1), "cheap": models_v2},
        sandbox=sandbox,
        local=True,
    )
    table = format_comparison(comparison)
    assert "strong" in table and "cheap" in table
    assert "FOUND" in table and "FALSE(1)" in table
    payload = comparison.to_dict()
    assert len(payload["variants"]) == 2
    assert payload["variants"][0]["cases"][0]["found"] is True
    assert payload["variants"][1]["cases"][0]["false_reports"] == 1


async def test_verifier_rejection_prevents_false_report_in_evals(tmp_path: Path) -> None:
    run_settings = load_settings(
        DEFAULT_CONFIG,
        env=TEST_ENV,
        overrides={
            "runs_dir": str(tmp_path / "runs"),
            "prompts_dir": str(PROJECT_ROOT / "prompts"),
        },
    )
    wrong_tests = GeneratedTests(
        tests=[
            DraftTest(
                claim_id="c1",
                category="normal",
                oracle="explicit",
                code="from stats import median\n\n\ndef test_wrong():\n    assert median([1, 2, 3, 4]) == 99\n",
                rationale="Wrong expectation.",
            )
        ]
    )
    wrong_bug = FailureAnalysis(
        classification="real_bug",
        root_cause="Bad report.",
        evidence=[],
        fix_suggestion="None.",
    )
    rejected = VerifierOutput(
        agrees=False,
        classification="incorrect_test",
        reason="Expected 99 does not match the mean of middle values.",
    )
    models = ModelRegistry.from_models(
        run_settings.models,
        {
            "explorer": ScriptedChatModel(script=[_median_explore()]),
            "test_gen": ScriptedChatModel(script=[wrong_tests]),
            "investigator": RoutedChatModel(routes={"test_wrong": wrong_bug}),
            "verifier": ScriptedChatModel(script=[rejected]),
            "minimizer": ScriptedChatModel(script=[]),
            "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])]),
        },
    )
    fail = pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", "E   assert 3 == 99")}))
    sandbox = FakeSandbox(
        probes=[probe_result(stdout="python 3.13.1\n")],
        pytest_runs=[fail, fail, fail, fail],
    )
    exp = await run_experiment(
        load_cases(["median_even"]),
        run_settings,
        models=models,
        sandbox=sandbox,
        local=True,
        work_dir=tmp_path / "work",
    )
    assert exp.outcomes[0].found is False
    assert exp.outcomes[0].false_reports == 0
    assert exp.summary_scores["total_false_reports"] == 0.0


def test_parse_variant_supports_investigate_modes(tmp_path: Path) -> None:
    fixed = parse_variant("fixed=investigate:fixed")
    agent = parse_variant("agent=investigate:agent")
    assert fixed.label == "fixed" and fixed.overrides == {
        "agents": {"investigate": {"mode": "fixed"}}
    }
    assert agent.label == "agent" and agent.overrides == {
        "agents": {"investigate": {"mode": "agent"}}
    }

    resolved = resolve_variant_settings(agent, base_config=DEFAULT_CONFIG, env=TEST_ENV)
    assert resolved.agents.investigate.mode == "agent"

    with pytest.raises(ValueError, match="investigate mode"):
        parse_variant("investigate:unknown")


def test_parse_variant_supports_explore_modes(tmp_path: Path) -> None:
    fixed = parse_variant("fixed=explore:fixed")
    agent = parse_variant("agent=explore:agent")
    assert fixed.label == "fixed" and fixed.overrides == {"agents": {"explore": {"mode": "fixed"}}}
    assert agent.label == "agent" and agent.overrides == {"agents": {"explore": {"mode": "agent"}}}

    resolved = resolve_variant_settings(agent, base_config=DEFAULT_CONFIG, env=TEST_ENV)
    assert resolved.agents.explore.mode == "agent"

    with pytest.raises(ValueError, match="explore mode"):
        parse_variant("explore:unknown")


def test_probe_only_evidence_does_not_count_as_grounded_bug(tmp_path: Path) -> None:
    settings = load_settings(DEFAULT_CONFIG, env=TEST_ENV)
    state = initial_state(
        RepoRef(url="https://example.com/repo"), TargetRef.parse("stats:median"), settings=settings
    )
    state["tests"] = {
        "t001": TestCase(
            id="t001",
            claim_id="c1",
            category="normal",
            oracle="explicit",
            code="def test_x(): ...",
            rationale="r",
        )
    }
    state["results"] = {"t001": TestResult(test_id="t001", outcome="failed")}
    state["findings"] = {
        "sig": Finding(
            signature="sig",
            classification="real_bug",
            root_cause="broken",
            evidence=(
                Evidence(
                    kind="probe",
                    file=None,
                    line_start=None,
                    line_end=None,
                    quote="exit_code=0; stdout=3",
                    grounded=True,
                ),
            ),
            confidence=0.5,
            test_ids=("t001",),
        )
    }
    case = load_cases(["median_even"])[0]
    run_res = RunResult(
        run_id="r1",
        run_dir=tmp_path,
        report_markdown=tmp_path / "report.md",
        report_json=tmp_path / "report.json",
        state=state,
    )
    from evals.run_cases import CaseOutcome

    eval_out = outcome_to_eval_output(
        CaseOutcome(case=case, result=run_res, reported=("t001",), confirmed=("t001",), seconds=1.0)
    )
    assert eval_out["grounded_bugs"] == 0


async def test_compare_variants_compares_fixed_vs_agent_investigate_modes(tmp_path: Path) -> None:
    base_cfg = tmp_path / "base.yaml"
    base_text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    base_text = base_text.replace(
        "prompts_dir: prompts", f"prompts_dir: {(PROJECT_ROOT / 'prompts').as_posix()}"
    )
    base_text = base_text.replace("runs_dir: runs", f"runs_dir: {(tmp_path / 'runs').as_posix()}")
    base_cfg.write_text(base_text, encoding="utf-8")

    v_fixed = parse_variant("fixed=investigate:fixed")
    v_agent = parse_variant("agent=investigate:agent")
    s_fixed = resolve_variant_settings(v_fixed, base_config=base_cfg, env=TEST_ENV)
    s_agent = resolve_variant_settings(v_agent, base_config=base_cfg, env=TEST_ENV)

    cite = _median_cite()
    tests = GeneratedTests(
        tests=[
            DraftTest(
                claim_id="c1",
                category="normal",
                oracle="explicit",
                code="from stats import median\n\n\ndef test_even():\n    assert median([1, 2, 3, 4]) == 2.5\n",
                rationale="Even count returns mean.",
            )
        ]
    )
    bug = FailureAnalysis(
        classification="real_bug",
        root_cause="Line 17 returns the upper middle value.",
        evidence=[cite],
        fix_suggestion="Return (ordered[middle - 1] + ordered[middle]) / 2.",
    )
    verdict = VerifierOutput(
        agrees=True,
        classification="real_bug",
        reason="Docstring requires mean of middle two values.",
    )
    minimal = MinimizedTest(
        code="from stats import median\n\n\ndef test_even():\n    assert median([1, 2]) == 1.5\n",
        rationale="Reduced.",
    )
    models_agent = ModelRegistry.from_models(
        s_agent.models,
        {
            "explorer": ScriptedChatModel(script=[_median_explore()]),
            "test_gen": ScriptedChatModel(script=[tests]),
            "investigator": ScriptedChatModel(
                script=[
                    tool_call(
                        "run_probe", "p1", code="from stats import median; print(median([1,2,3,4]))"
                    ),
                    AIMessage(content="Probe printed 3."),
                    bug,
                ]
            ),
            "verifier": ScriptedChatModel(script=[verdict]),
            "minimizer": ScriptedChatModel(script=[minimal]),
            "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])]),
        },
    )

    fail = pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", "E   assert 3 == 2.5")}))
    passed = pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"}))
    sandbox = FakeSandbox(
        probes=[
            probe_result(stdout="python 3.13.1\n"),
            probe_result(stdout="python 3.13.1\n"),
            probe_result(stdout="3\n"),
        ],
        pytest_runs=[fail, fail, fail, fail, fail, passed, fail, fail, fail, fail, fail, passed],
    )

    comparison = await compare_variants(
        [v_fixed, v_agent],
        load_cases(["median_even"]),
        base_config=base_cfg,
        env=TEST_ENV,
        models_by_label={"fixed": _median_models(s_fixed), "agent": models_agent},
        sandbox=sandbox,
        local=True,
    )
    table = format_comparison(comparison)
    assert "fixed" in table and "agent" in table
    payload = comparison.to_dict()
    assert payload["variants"][0]["investigate_mode"] == "fixed"
    assert payload["variants"][0]["cases"][0]["agent_probes"] == 0
    assert payload["variants"][1]["investigate_mode"] == "agent"
    assert payload["variants"][1]["cases"][0]["agent_steps"] == 2
    assert payload["variants"][1]["cases"][0]["agent_probes"] == 1
    assert payload["variants"][1]["cases"][0]["found"] is True


async def test_compare_variants_compares_fixed_vs_agent_explore_modes(tmp_path: Path) -> None:
    base_cfg = tmp_path / "base.yaml"
    base_text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    base_text = base_text.replace(
        "prompts_dir: prompts", f"prompts_dir: {(PROJECT_ROOT / 'prompts').as_posix()}"
    )
    base_text = base_text.replace("runs_dir: runs", f"runs_dir: {(tmp_path / 'runs').as_posix()}")
    base_cfg.write_text(base_text, encoding="utf-8")

    v_fixed = parse_variant("fixed=explore:fixed")
    v_agent = parse_variant("agent=explore:agent")
    s_fixed = resolve_variant_settings(v_fixed, base_config=base_cfg, env=TEST_ENV)
    s_agent = resolve_variant_settings(v_agent, base_config=base_cfg, env=TEST_ENV)

    cite = _median_cite()
    tests = GeneratedTests(
        tests=[
            DraftTest(
                claim_id="c1",
                category="normal",
                oracle="explicit",
                code="from stats import median\n\n\ndef test_even():\n    assert median([1, 2, 3, 4]) == 2.5\n",
                rationale="Even count returns mean.",
            )
        ]
    )
    bug = FailureAnalysis(
        classification="real_bug",
        root_cause="Line 17 returns the upper middle value.",
        evidence=[cite],
        fix_suggestion="Return (ordered[middle - 1] + ordered[middle]) / 2.",
    )
    verdict = VerifierOutput(
        agrees=True,
        classification="real_bug",
        reason="Docstring requires mean of middle two values.",
    )
    minimal = MinimizedTest(
        code="from stats import median\n\n\ndef test_even():\n    assert median([1, 2]) == 1.5\n",
        rationale="Reduced.",
    )
    models_agent = ModelRegistry.from_models(
        s_agent.models,
        {
            "explorer": ScriptedChatModel(
                script=[
                    tool_call("read_file", "r1", path="stats.py", start=1, end=20),
                    AIMessage(content="Read stats.py docstring."),
                    _median_explore(),
                ]
            ),
            "test_gen": ScriptedChatModel(script=[tests]),
            "investigator": RoutedChatModel(routes={"test_even": bug}),
            "verifier": ScriptedChatModel(script=[verdict]),
            "minimizer": ScriptedChatModel(script=[minimal]),
            "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])]),
        },
    )

    fail = pytest_run(exit_code=1, junit_xml=junit_xml({"t001": ("failed", "E   assert 3 == 2.5")}))
    passed = pytest_run(exit_code=0, junit_xml=junit_xml({"t001": "passed"}))
    sandbox = FakeSandbox(
        probes=[
            probe_result(stdout="python 3.13.1\n"),
            probe_result(stdout="python 3.13.1\n"),
        ],
        pytest_runs=[fail, fail, fail, fail, fail, passed, fail, fail, fail, fail, fail, passed],
    )

    comparison = await compare_variants(
        [v_fixed, v_agent],
        load_cases(["median_even"]),
        base_config=base_cfg,
        env=TEST_ENV,
        models_by_label={"fixed": _median_models(s_fixed), "agent": models_agent},
        sandbox=sandbox,
        local=True,
    )
    table = format_comparison(comparison)
    assert "fixed" in table and "agent" in table
    payload = comparison.to_dict()
    assert payload["variants"][0]["explore_mode"] == "fixed"
    assert payload["variants"][0]["cases"][0]["agent_steps"] == 0
    assert payload["variants"][1]["explore_mode"] == "agent"
    assert payload["variants"][1]["cases"][0]["agent_steps"] == 2
    assert payload["variants"][1]["cases"][0]["agent_probes"] == 0
    assert payload["variants"][1]["cases"][0]["found"] is True
