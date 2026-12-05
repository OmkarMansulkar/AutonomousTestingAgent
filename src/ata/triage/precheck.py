"""Failures that code can classify without asking a model.

Some failures say nothing about the code under test: the test file would not import,
the run was cut off, a time limit was hit. Deciding these in code is cheaper and more
reliable than a model call, and it keeps obvious non-bugs away from the model.
"""

from collections.abc import Sequence

from ata.sandbox.results import NO_RESULT, is_repo_frame, is_test_frame, normalise_message
from ata.schemas import Classification, TestResult

# Raised by a test's own code, these mean the test is broken, not the target.
_BROKEN_TEST_ERRORS = frozenset(
    {"NameError", "ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError"}
)
_BASELINE_ENV_ERRORS = frozenset(
    {
        "ImportError",
        "ModuleNotFoundError",
        "OSError",
        "FileNotFoundError",
        "PermissionError",
        "ConnectionError",
    }
)


def precheck(
    result: TestResult, *, baseline_failures: Sequence[str] = ()
) -> tuple[Classification, str] | None:
    """Return a classification and its reason, or ``None`` when a model must look."""
    if result.message == NO_RESULT:
        return "environment", "The test run stopped before this test reported a result."
    if result.exc_type == "Timeout":
        return (
            "environment",
            "The test hit its time limit. This can be a hang in the code under test, but "
            "a time limit alone is not treated as evidence of a bug.",
        )
    matched = matches_baseline(result, baseline_failures)
    if matched is not None:
        return (
            "environment",
            f"Matches a baseline failure in the repository's own tests ({matched}).",
        )
    if result.outcome == "error":
        return (
            "incorrect_test",
            f"The test could not be collected or set up: {result.exc_type or 'error'}"
            f"{': ' + result.message if result.message else ''}",
        )
    frame = result.failing_frame
    if result.exc_type in _BROKEN_TEST_ERRORS and frame is not None and is_test_frame(frame):
        return (
            "incorrect_test",
            f"The test's own code raised {result.exc_type}: {result.message or ''}".strip(),
        )
    return None


def matches_baseline(result: TestResult, baseline_failures: Sequence[str]) -> str | None:
    """Return the matching baseline failure entry when ``result`` hits a pre-existing failure."""
    if not baseline_failures:
        return None
    candidates: set[str] = set()
    frame = result.failing_frame
    if frame is not None and is_repo_frame(frame):
        exc = result.exc_type or result.outcome
        candidates.add(f"{exc}@{frame.file}:{frame.function}:{normalise_message(result.message)}")
    if result.exc_type and (result.outcome == "error" or result.exc_type in _BASELINE_ENV_ERRORS):
        candidates.add(f"{result.exc_type}:{normalise_message(result.message)}")
    if not candidates:
        return None
    for entry in baseline_failures:
        sig = entry.rsplit(" :: ", 1)[-1]
        if entry in candidates or sig in candidates:
            return entry
    return None
