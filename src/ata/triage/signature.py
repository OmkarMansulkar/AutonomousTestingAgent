"""Group failures that are the same defect.

Ten tests that trip over one bug should cost one analysis, not ten. Two failures share
a signature when the same exception comes out of the same place in the repository with
the same message once numbers and quoted values are masked.
"""

from collections.abc import Mapping

from ata.sandbox.results import is_repo_frame
from ata.sandbox.results import normalise_message as normalise_message
from ata.schemas import TestCase, TestResult


def failure_signature(test: TestCase, result: TestResult) -> str:
    """The identity of a failure.

    When the exception was raised inside the repository, where it was raised identifies
    the defect. When it was raised in the test itself (a failed assertion, an expected
    exception that never came), the frame says nothing about the code, so the claim
    being checked identifies it instead.
    """
    exc_type = result.exc_type or result.outcome
    frame = result.failing_frame
    if frame is not None and is_repo_frame(frame):
        return f"{exc_type}@{frame.file}:{frame.function}:{normalise_message(result.message)}"
    return f"{exc_type}@claim:{test.claim_id}"


def cluster_failures(
    tests: Mapping[str, TestCase], results: Mapping[str, TestResult]
) -> dict[str, list[str]]:
    """Signature -> ids of the failing tests that share it, in a stable order."""
    clusters: dict[str, list[str]] = {}
    for test_id in sorted(results):
        result = results[test_id]
        if result.outcome in ("failed", "error") and test_id in tests:
            clusters.setdefault(failure_signature(tests[test_id], result), []).append(test_id)
    return clusters
