"""Confidence in a bug, computed by code from things that can be observed.

A model's own statement of confidence is not used: it is poorly calibrated and differs
between providers. Each signal below is a fact about the run.

All six signals combine into a score up to 1.00: grounded evidence strength (0.35),
failure inside the target or at an assertion (0.15), a second failing test with the same
signature (0.05), three consistent reruns (0.20), an independent verifier agreeing
(0.15), and a minimised test that still fails (0.10).
"""

from collections.abc import Sequence

from ata.sandbox.results import is_repo_frame
from ata.schemas import Claim, Classification, Outcome, TestResult

STRONG_EVIDENCE = 0.35
MEDIUM_EVIDENCE = 0.20
FAILS_IN_TARGET_OR_ASSERTION = 0.15
THREE_RERUNS_AGREE = 0.20
VERIFIER_AGREES = 0.15
MINIMISED_STILL_FAILS = 0.10
SECOND_TEST_SAME_SIGNATURE = 0.05
RERUN_COUNT = 3

# Exceptions a test raises when its check fails, as opposed to when its setup breaks.
_ASSERTION_FAILURES = frozenset({"AssertionError", "Failed"})


def score_confidence(
    classification: Classification,
    claim: Claim | None,
    result: TestResult,
    *,
    failing_tests: int,
    reruns: Sequence[Outcome] = (),
    verifier_agrees: bool | None = None,
    minimised_still_fails: bool | None = None,
) -> tuple[float, tuple[str, ...]]:
    """Return the confidence and the signals it was built from.

    Only a ``real_bug`` is scored. For every other class the question "how sure are we
    that this is a bug" does not apply, and the confidence is zero.
    """
    if classification != "real_bug":
        return 0.0, ()

    score = 0.0
    signals: list[str] = []
    strength = claim.strength if claim is not None else "none"
    if strength == "strong":
        score += STRONG_EVIDENCE
        signals.append(
            f"the claim rests on strong evidence found in the repository (+{STRONG_EVIDENCE})"
        )
    elif strength == "medium":
        score += MEDIUM_EVIDENCE
        signals.append(f"the claim rests on medium evidence only (+{MEDIUM_EVIDENCE})")
    else:
        signals.append("no grounded evidence supports the claim (+0)")

    frame = result.failing_frame
    in_target = frame is not None and is_repo_frame(frame)
    if in_target or result.exc_type in _ASSERTION_FAILURES:
        score += FAILS_IN_TARGET_OR_ASSERTION
        where = "inside the code under test" if in_target else "at the test's assertion"
        signals.append(
            f"the failure is {where}, not in test setup (+{FAILS_IN_TARGET_OR_ASSERTION})"
        )

    if failing_tests >= 2:
        score += SECOND_TEST_SAME_SIGNATURE
        signals.append(f"a second test fails the same way (+{SECOND_TEST_SAME_SIGNATURE})")

    if len(reruns) >= RERUN_COUNT and all(outcome == "failed" for outcome in reruns):
        score += THREE_RERUNS_AGREE
        signals.append(f"all {len(reruns)} reruns failed the same way (+{THREE_RERUNS_AGREE})")
    elif reruns:
        signals.append(f"reruns did not all fail cleanly: {', '.join(reruns)} (+0)")
    else:
        signals.append("reruns not run (+0)")

    if verifier_agrees is True:
        score += VERIFIER_AGREES
        signals.append(f"an independent verifier agrees (+{VERIFIER_AGREES})")
    elif verifier_agrees is False:
        signals.append("the independent verifier disagreed (+0)")
    else:
        signals.append("independent verifier not run (+0)")

    if minimised_still_fails is True:
        score += MINIMISED_STILL_FAILS
        signals.append(f"the minimised test still fails (+{MINIMISED_STILL_FAILS})")
    elif minimised_still_fails is False:
        signals.append("minimisation did not produce a failing smaller test (+0)")
    else:
        signals.append("test minimisation not run (+0)")

    return round(score, 2), tuple(signals)
