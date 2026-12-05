"""The seeded cases, and one full run on a case, against real Docker."""

from pathlib import Path

import pytest
from evals.run_cases import Case, format_table, load_cases, materialise, run_case

from ata.models import ModelRegistry
from ata.sandbox.docker import DockerSandbox
from ata.sandbox.results import parse_junit
from ata.schemas import (
    ClaimDraft,
    DraftTest,
    EvidenceDraft,
    ExploreOutput,
    FailureAnalysis,
    GapOutput,
    GeneratedTests,
    MinimizedTest,
    VerifierOutput,
)
from ata.settings import Settings
from tests.fakes import RoutedChatModel, ScriptedChatModel

pytestmark = pytest.mark.integration

CASES = load_cases()


def test_the_dataset_has_five_seeded_cases_and_one_correct_one() -> None:
    assert len([case for case in CASES if case.has_bug]) == 5
    assert len([case for case in CASES if not case.has_bug]) == 1


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
async def test_each_case_is_what_it_claims_to_be(
    case: Case, sandbox: DockerSandbox, tmp_path: Path
) -> None:
    """The witness test passes on the fixed version, and fails on the version under
    test exactly when the case says it holds a bug."""
    outcomes = {}
    for version in ("under_test", "fixed"):
        build = await sandbox.build(materialise(case, version, tmp_path / version))
        assert build.ok and build.image is not None, build.log_tail
        run = await sandbox.run_pytest(build.image, test_files={"test_w1.py": case.witness})
        outcomes[version] = parse_junit(run.junit_xml, ["w1"])["w1"].outcome
    assert outcomes["fixed"] == "passed"
    assert outcomes["under_test"] == ("failed" if case.has_bug else "passed")


def scripted_models(settings: Settings) -> ModelRegistry:
    """What a model would plausibly answer for the median case, written by hand."""
    rule = "For an even\n    number it is the mean of the two middle values."
    cite = EvidenceDraft(kind="docstring", file="stats.py", line_start=7, line_end=8, quote=rule)
    explore = ExploreOutput(
        summary="Returns the median of a list of numbers.",
        claims=[
            ClaimDraft(
                kind="returns",
                statement="For an even number of values, returns the mean of the two middle values.",
                evidence=[cite],
            ),
            ClaimDraft(
                kind="returns",
                statement="For an odd number of values, returns the middle value after sorting.",
                evidence=[
                    EvidenceDraft(
                        kind="docstring",
                        file="stats.py",
                        line_start=7,
                        line_end=7,
                        quote="For an odd number of values this is the middle value after sorting.",
                    )
                ],
            ),
        ],
        open_questions=[],
        flagged_text=[],
    )

    def test(claim: str, name: str, check: str) -> DraftTest:
        code = f"from stats import median\n\n\ndef {name}():\n    {check}\n"
        return DraftTest(
            claim_id=claim,
            category="normal",
            oracle="explicit",
            code=code,
            rationale=f"{name} fails.",
        )

    tests = GeneratedTests(
        tests=[
            test("c1", "test_even_count", "assert median([1, 2, 3, 4]) == 2.5"),
            test("c2", "test_odd_count", "assert median([3, 1, 2]) == 2"),
            # A wrong test: it fails on correct code too, so its report must count as false.
            test("c2", "test_wrong_expectation", "assert median([1, 2, 3]) == 3"),
        ]
    )
    bug = FailureAnalysis(
        classification="real_bug",
        root_cause="Line 17 returns the upper middle value for an even count.",
        evidence=[cite],
        fix_suggestion="Return the mean of ordered[middle - 1] and ordered[middle].",
    )
    investigator = RoutedChatModel(
        routes={
            "test_even_count": bug,
            "test_wrong_expectation": bug.model_copy(update={"root_cause": "A wrong report."}),
        }
    )
    verifier = RoutedChatModel(
        routes={
            "test_even_count": VerifierOutput(
                agrees=True,
                classification="real_bug",
                reason="Docstring requires mean of the two middle values.",
            ),
            "test_wrong_expectation": VerifierOutput(
                agrees=True,
                classification="real_bug",
                reason="Scripted false approval to test reference-code check.",
            ),
        }
    )
    minimizer = RoutedChatModel(
        routes={
            "test_even_count": MinimizedTest(
                code="from stats import median\n\n\ndef test_even_count():\n    assert median([1, 2]) == 1.5\n",
                rationale="Shrank to two elements.",
            ),
            "test_wrong_expectation": MinimizedTest(
                code="from stats import median\n\n\ndef test_wrong_expectation():\n    assert median([1]) == 2\n",
                rationale="Shrank to one element.",
            ),
        }
    )
    return ModelRegistry.from_models(
        settings.models,
        {
            "explorer": ScriptedChatModel(script=[explore]),
            "test_gen": ScriptedChatModel(script=[tests]),
            "investigator": investigator,
            "verifier": verifier,
            "minimizer": minimizer,
            "gaps": ScriptedChatModel(script=[GapOutput(gaps=[])]),
        },
    )


async def test_a_full_run_on_a_seeded_case_confirms_the_real_bug_and_exposes_the_false_one(
    docker_settings: Settings, tmp_path: Path
) -> None:
    (case,) = load_cases(["median_even"])
    outcome = await run_case(
        case, docker_settings, tmp_path / "work", models=scripted_models(docker_settings)
    )
    state = outcome.result.state

    assert state["stop_reason"] == "converged"
    assert state["env"] is not None and state["env"].python_version is not None
    assert {i: r.outcome for i, r in state["results"].items()} == {
        "t001": "failed",
        "t002": "passed",
        "t003": "failed",
    }
    assert outcome.reported == ("t001", "t003")
    assert outcome.confirmed == ("t001",), "only the test that passes on the fixed code counts"
    assert outcome.found and outcome.false_reports == 1

    report = outcome.result.report_markdown.read_text(encoding="utf-8")
    assert "Line 17 returns the upper middle value" in report
    failing = outcome.result.run_dir / "failing_tests" / "test_t001.py"
    assert "median([1, 2, 3, 4]) == 2.5" in failing.read_text(encoding="utf-8")

    table = format_table([outcome])
    assert "Seeded bugs found: 1 of 1" in table and "False reports: 1" in table
