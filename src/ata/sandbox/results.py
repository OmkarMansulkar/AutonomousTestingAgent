"""Turn what pytest wrote inside the sandbox into typed results.

Results are read from structured files (JUnit XML, coverage JSON), never from the
console log. Both files were written next to untrusted code, so they are parsed
defensively and everything taken from them is treated as data.
"""

import json
import re
from collections.abc import Iterable
from xml.etree import ElementTree

from ata.repo.ast_index import is_test_file
from ata.schemas import CoverageSnapshot, Frame, Outcome, TestResult

GENERATED_TESTS_DIR = "/tmp/ata/tests/"  # noqa: S108 - a path inside the container
GENERATED_FRAME_PREFIX = "<generated>/"
NO_RESULT = "no result: the run stopped before this test reported"
MAX_BASELINE_FAILURES = 200

_TEST_ID = re.compile(r"^test_(?P<id>[A-Za-z0-9]+)$")
_FRAME = re.compile(r"^(?P<file>[^\s:][^:\n]*\.py):(?P<line>\d+): in (?P<function>.+)$", re.M)
_ERROR_LINE = re.compile(r"^E\s+(?P<text>\S.*)$", re.M)
_EXCEPTION = re.compile(r"^(?P<type>(?:[A-Za-z_]\w*\.)*[A-Z]\w*)(?::\s*(?P<message>.*))?$", re.S)
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_NUMBER = re.compile(r"\d+(\.\d+)?")
_SEVERITY: dict[Outcome, int] = {"skipped": 0, "passed": 1, "failed": 2, "error": 3}


def normalise_message(message: str | None) -> str:
    """Mask quoted values and numbers so structurally identical errors share a signature."""
    masked = _NUMBER.sub("N", _QUOTED.sub("'...'", message or ""))
    return " ".join(masked.split())[:80]


def generated_file_name(test_id: str) -> str:
    """Each generated test lives in its own file, so a result maps back to exactly one test."""
    return f"test_{test_id}.py"


def parse_junit(
    xml_text: str | None, test_ids: Iterable[str], *, tail_bytes: int = 4096
) -> dict[str, TestResult]:
    """One result per expected test.

    A test file can yield several JUnit cases (a parametrized test); the worst outcome
    wins and its details are kept. A test with no case at all is an error, not a pass.
    """
    results: dict[str, TestResult] = {}
    for case in _cases(xml_text):
        test_id = _test_id(case)
        if test_id is None:
            continue
        result = _result(test_id, case, tail_bytes)
        current = results.get(test_id)
        if current is None or _SEVERITY[result.outcome] > _SEVERITY[current.outcome]:
            results[test_id] = result
    for test_id in test_ids:
        results.setdefault(test_id, TestResult(test_id=test_id, outcome="error", message=NO_RESULT))
    return results


def parse_baseline_failures(xml_text: str | None) -> tuple[str, ...]:
    """Extract failure/error signatures from a repository's own baseline test suite."""
    entries: list[str] = []
    seen: set[str] = set()
    for case in _cases(xml_text):
        for tag, outcome in (("error", "error"), ("failure", "failed")):
            detail = case.find(tag)
            if detail is None:
                continue
            text = detail.text or ""
            attribute = detail.get("message") or ""
            exc_type, message = _exception(text, attribute)
            frame = _failing_frame(text)
            if frame is not None and is_repo_frame(frame) and not is_test_file(frame.file):
                sig = (
                    f"{exc_type or outcome}@{frame.file}:{frame.function}:"
                    f"{normalise_message(message)}"
                )
            elif exc_type:
                sig = f"{exc_type}:{normalise_message(message)}"
            else:
                sig = f"{outcome}:{normalise_message(message)}"
            classname = (case.get("classname") or "").strip()
            name = (case.get("name") or "").strip()
            label = f"{classname}::{name}" if classname and name else (classname or name or "test")
            entry = f"{label} :: {sig}"
            if entry not in seen:
                seen.add(entry)
                entries.append(entry)
                if len(entries) >= MAX_BASELINE_FAILURES:
                    return tuple(entries)
            break
    return tuple(entries)


def _cases(xml_text: str | None) -> list[ElementTree.Element]:
    if not xml_text:
        return []
    # pytest never writes a DOCTYPE. Refusing one closes off entity-expansion tricks
    # from a tampered file before the parser sees it.
    if "<!DOCTYPE" in xml_text or "<!ENTITY" in xml_text:
        return []
    try:
        root = ElementTree.fromstring(xml_text)  # noqa: S314 - DOCTYPE rejected above
    except ElementTree.ParseError:
        return []
    return list(root.iter("testcase"))


def _test_id(case: ElementTree.Element) -> str | None:
    # A normal case has classname "test_<id>" (or "test_<id>.TestClass"). A file that
    # failed to import has an empty classname and the module name in "name".
    module = (case.get("classname") or "").split(".")[0] or (case.get("name") or "")
    match = _TEST_ID.match(module)
    return match.group("id") if match else None


def _result(test_id: str, case: ElementTree.Element, tail_bytes: int) -> TestResult:
    for tag, outcome in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")):
        detail = case.find(tag)
        if detail is None:
            continue
        text = detail.text or ""
        attribute = detail.get("message") or ""
        if outcome == "skipped":
            return TestResult(test_id=test_id, outcome="skipped", message=attribute[:500] or None)
        exc_type, message = _exception(text, attribute)
        return TestResult(
            test_id=test_id,
            outcome="error" if outcome == "error" else "failed",
            exc_type=exc_type,
            message=message,
            failing_frame=_failing_frame(text),
            traceback_tail=_tail(text, tail_bytes),
        )
    return TestResult(test_id=test_id, outcome="passed")


def _exception(text: str, attribute: str) -> tuple[str | None, str | None]:
    """The exception type and message of a failure.

    pytest marks the error lines of a traceback with a leading ``E``. The first of them
    names the exception, except for a bare ``assert``, which shows the comparison.
    """
    lines = [match.group("text") for match in _ERROR_LINE.finditer(text)]
    first = lines[0] if lines else attribute.splitlines()[0] if attribute else ""
    if not first:
        return None, None
    if first.startswith("assert ") or first == "assert":
        return "AssertionError", first[:500]
    match = _EXCEPTION.match(first)
    if match is None:
        return None, first[:500]
    exc_type = match.group("type")
    message = (match.group("message") or "").strip()
    if exc_type == "Failed" and message.startswith("Timeout"):
        exc_type = "Timeout"
    return exc_type, message[:500] or None


def _failing_frame(text: str) -> Frame | None:
    """The innermost frame inside the repository, or failing that, inside the test.

    Frames in the repository are what tie a failure to the code under test; frames in
    the standard library or in pytest are skipped. A frame in a generated test gets the
    ``<generated>/`` prefix, so it can never be mistaken for a repository file that
    happens to have the same name.
    """
    in_repo: list[Frame] = []
    in_test: list[Frame] = []
    for match in _FRAME.finditer(text):
        file, line, function = (
            match.group("file"),
            int(match.group("line")),
            match.group("function"),
        )
        if file.startswith(GENERATED_TESTS_DIR):
            name = GENERATED_FRAME_PREFIX + file[len(GENERATED_TESTS_DIR) :]
            in_test.append(Frame(file=name, line=line, function=function))
        elif not file.startswith("/"):
            # pytest prints paths under the working directory, which is the repository,
            # as relative paths. Anything absolute is the standard library or a tool.
            in_repo.append(Frame(file=file, line=line, function=function))
    if in_repo:
        return in_repo[-1]
    return in_test[-1] if in_test else None


def is_test_frame(frame: Frame) -> bool:
    return frame.file.startswith(GENERATED_FRAME_PREFIX)


def is_repo_frame(frame: Frame) -> bool:
    return not frame.file.startswith(("/", GENERATED_FRAME_PREFIX))


def _tail(text: str, limit: int) -> str | None:
    if not text:
        return None
    encoded = text.encode("utf-8")
    return text if len(encoded) <= limit else encoded[-limit:].decode("utf-8", errors="replace")


def parse_coverage(
    json_text: str | None, *, file: str, line_start: int, line_end: int
) -> CoverageSnapshot | None:
    """Coverage of the target's own lines, from coverage.py's JSON report."""
    if not json_text:
        return None
    try:
        report = json.loads(json_text)
        files = report["files"]
        entry = files.get(file) or files.get(f"/workspace/repo/{file}")
        if entry is None:
            return None
        executed = {int(line) for line in entry["executed_lines"]}
        missing = {int(line) for line in entry["missing_lines"]}
        taken = [pair for pair in entry.get("executed_branches", []) if len(pair) == 2]
        not_taken = [pair for pair in entry.get("missing_branches", []) if len(pair) == 2]
    except (ValueError, KeyError, TypeError):
        return None

    def inside(line: int) -> bool:
        return line_start <= abs(line) <= line_end

    lines_hit = len([line for line in executed if inside(line)])
    lines_missed = sorted(line for line in missing if inside(line))
    branches_hit = len([pair for pair in taken if inside(int(pair[0]))])
    branches_missed = len([pair for pair in not_taken if inside(int(pair[0]))])
    return CoverageSnapshot(
        line_percent=_percent(lines_hit, lines_hit + len(lines_missed)),
        branch_percent=_percent(branches_hit, branches_hit + branches_missed),
        missing_lines=tuple(lines_missed),
    )


def _percent(hit: int, total: int) -> float:
    return 100.0 if total == 0 else round(100.0 * hit / total, 1)
