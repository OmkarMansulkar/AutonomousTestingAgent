import pytest

from ata.sandbox.results import NO_RESULT
from ata.schemas import Claim, Evidence, EvidenceKind, Frame, Outcome, TestCase, TestResult
from ata.triage.precheck import precheck
from ata.triage.score import score_confidence
from ata.triage.signature import cluster_failures, failure_signature, normalise_message


def case(test_id: str, claim_id: str = "c1") -> TestCase:
    return TestCase(
        id=test_id, claim_id=claim_id, category="edge", oracle="explicit", code="...", rationale="r"
    )


def failed(
    test_id: str,
    exc_type: str = "AssertionError",
    message: str = "assert 1 == 2",
    frame: Frame | None = None,
) -> TestResult:
    frame = frame or Frame(file=f"<generated>/test_{test_id}.py", line=5, function="test_x")
    return TestResult(
        test_id=test_id, outcome="failed", exc_type=exc_type, message=message, failing_frame=frame
    )


IN_TARGET = Frame(file="pricing.py", line=12, function="apply_discount")


def claim(*kinds: EvidenceKind) -> Claim:
    evidence = tuple(
        Evidence(
            kind=kind, file="pricing.py", line_start=1, line_end=1, quote="q" * 8, grounded=True
        )
        for kind in kinds
    )
    strength = (
        "strong"
        if "docstring" in kinds
        else "medium"
        if "caller" in kinds
        else "weak"
        if kinds
        else "none"
    )
    return Claim(id="c1", kind="returns", statement="s", evidence=evidence, strength=strength)


# ----------------------------------------------------------------------- signature


def test_exceptions_from_one_place_in_the_repository_are_one_defect() -> None:
    first = failed("t001", "ZeroDivisionError", "division by zero", IN_TARGET)
    second = failed("t002", "ZeroDivisionError", "division by zero", IN_TARGET)
    assert failure_signature(case("t001", "c1"), first) == failure_signature(
        case("t002", "c7"), second
    )


def test_messages_are_compared_with_values_masked() -> None:
    assert normalise_message("index 5 out of range for 'abc'") == normalise_message(
        'index 17 out of range for "xyz"'
    )
    assert normalise_message(None) == ""


def test_failed_checks_are_grouped_by_the_claim_they_check() -> None:
    # A failed assertion is raised in the test, so its frame says nothing about the code.
    same_claim = failure_signature(case("t001", "c2"), failed("t001"))
    assert same_claim == failure_signature(
        case("t002", "c2"), failed("t002", message="assert 3 == 4")
    )
    assert same_claim != failure_signature(case("t003", "c3"), failed("t003"))


def test_a_file_in_the_repository_named_like_a_test_is_not_a_generated_test() -> None:
    in_repo = Frame(file="test_helpers.py", line=3, function="build")
    signature = failure_signature(case("t001"), failed("t001", "KeyError", "'x'", in_repo))
    assert signature.startswith("KeyError@test_helpers.py:build")


def test_clusters_hold_failing_tests_only_in_a_stable_order() -> None:
    tests = {test_id: case(test_id, "c2") for test_id in ("t001", "t002", "t003", "t004")}
    results = {
        "t003": failed("t003"),
        "t001": failed("t001"),
        "t002": TestResult(test_id="t002", outcome="passed"),
        "t004": failed("t004", "TypeError", "bad operand", IN_TARGET),
        "t999": failed("t999"),  # a result with no known test is ignored
    }
    clusters = cluster_failures(tests, results)
    assert list(clusters.values()) == [["t001", "t003"], ["t004"]]


# ------------------------------------------------------------------------ precheck


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (TestResult(test_id="t", outcome="error", message=NO_RESULT), "environment"),
        (failed("t", "Timeout", "Timeout (>10.0s) from pytest-timeout."), "environment"),
        (
            TestResult(
                test_id="t", outcome="error", exc_type="ImportError", message="cannot import name"
            ),
            "incorrect_test",
        ),
        (failed("t", "NameError", "name 'x' is not defined"), "incorrect_test"),
    ],
    ids=["no result", "time limit", "collection error", "broken test code"],
)
def test_failures_code_can_decide(result: TestResult, expected: str) -> None:
    decided = precheck(result)
    assert decided is not None and decided[0] == expected and decided[1]


@pytest.mark.parametrize(
    "result",
    [
        failed("t"),
        failed("t", "Failed", "DID NOT RAISE ValueError"),
        failed("t", "NameError", "name 'x' is not defined", IN_TARGET),  # raised by the target
        failed("t", "TypeError", "unsupported operand", IN_TARGET),
    ],
    ids=["assertion", "did not raise", "NameError in the target", "TypeError in the target"],
)
def test_failures_that_need_a_closer_look(result: TestResult) -> None:
    assert precheck(result) is None


def test_precheck_matches_baseline_failures_as_environment() -> None:
    baseline = (
        "tests.test_db::test_connect :: FileNotFoundError@src/app/db.py:connect:missing /etc/app.conf",
        "tests.test_broken :: ModuleNotFoundError:No module named '...'",
    )
    same_repo_crash = failed(
        "t001",
        "FileNotFoundError",
        "missing /etc/other.conf",
        Frame(file="src/app/db.py", line=12, function="connect"),
    )
    # Message has quoted/path text only if numbers differ, or exact normalised message:
    same_repo_crash_same_msg = failed(
        "t001",
        "FileNotFoundError",
        "missing /etc/app.conf",
        Frame(file="src/app/db.py", line=12, function="connect"),
    )
    decided = precheck(same_repo_crash_same_msg, baseline_failures=baseline)
    assert decided is not None and decided[0] == "environment"

    same_import_err = TestResult(
        test_id="t002",
        outcome="error",
        exc_type="ModuleNotFoundError",
        message="No module named 'other_missing'",
    )
    decided_import = precheck(same_import_err, baseline_failures=baseline)
    assert decided_import is not None and decided_import[0] == "environment"

    # Unrelated assertion failure does not match baseline failures.
    assert precheck(failed("t003"), baseline_failures=baseline) is None
    # Different message does not falsely match.
    assert precheck(same_repo_crash, baseline_failures=baseline) is None


# --------------------------------------------------------------------------- score


def test_only_a_real_bug_is_scored() -> None:
    for classification in ("incorrect_test", "environment", "ambiguous_intent"):
        assert score_confidence(
            classification, claim("docstring"), failed("t"), failing_tests=3
        ) == (0.0, ())


@pytest.mark.parametrize(
    ("kinds", "result", "failing", "expected"),
    [
        (("docstring",), failed("t", frame=IN_TARGET), 2, 0.55),
        (("docstring",), failed("t"), 1, 0.50),
        (("caller",), failed("t"), 1, 0.35),
        (("name_only",), failed("t"), 1, 0.15),
        ((), failed("t", "KeyError", "'x'"), 1, 0.0),  # raised in test code, not an assertion
    ],
)
def test_confidence_adds_up_the_signals_that_are_present(
    kinds: tuple[EvidenceKind, ...], result: TestResult, failing: int, expected: float
) -> None:
    confidence, signals = score_confidence("real_bug", claim(*kinds), result, failing_tests=failing)
    assert confidence == expected
    assert "reruns not run" in signals[-3]
    assert "independent verifier not run" in signals[-2]
    assert "test minimisation not run" in signals[-1]


def test_unchecked_phase_three_signals_leave_score_at_base_ceiling() -> None:
    best, _ = score_confidence(
        "real_bug", claim("docstring"), failed("t", frame=IN_TARGET), failing_tests=9
    )
    assert best == 0.55


@pytest.mark.parametrize(
    ("reruns", "verifier_agrees", "minimised_still_fails", "expected"),
    [
        (("failed", "failed", "failed"), True, True, 1.0),
        (("failed", "failed", "failed"), True, False, 0.9),
        (("failed", "failed", "failed"), False, False, 0.75),
        (("failed", "passed", "failed"), True, True, 0.8),
        (("failed", "failed"), True, True, 0.8),  # fewer than 3 reruns gets no stability credit
        (("failed", "error", "failed"), True, True, 0.8),
        ((), None, None, 0.55),
    ],
)
def test_phase_three_signals_combine_to_one_point_zero(
    reruns: tuple[Outcome, ...],
    verifier_agrees: bool | None,
    minimised_still_fails: bool | None,
    expected: float,
) -> None:
    confidence, signals = score_confidence(
        "real_bug",
        claim("docstring"),
        failed("t", frame=IN_TARGET),
        failing_tests=2,
        reruns=reruns,
        verifier_agrees=verifier_agrees,
        minimised_still_fails=minimised_still_fails,
    )
    assert confidence == expected
    if expected == 1.0:
        assert any("all 3 reruns failed" in s for s in signals)
        assert any("independent verifier agrees" in s for s in signals)
        assert any("minimised test still fails" in s for s in signals)


def test_a_bug_without_a_claim_gets_no_credit_for_evidence() -> None:
    confidence, signals = score_confidence("real_bug", None, failed("t"), failing_tests=1)
    assert confidence == 0.15 and "no grounded evidence" in signals[0]
