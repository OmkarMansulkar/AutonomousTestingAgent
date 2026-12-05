"""Parsing what pytest wrote in the sandbox. The XML samples are real pytest output."""

import json

from ata.sandbox.results import (
    NO_RESULT,
    generated_file_name,
    is_repo_frame,
    is_test_frame,
    parse_baseline_failures,
    parse_coverage,
    parse_junit,
)

REAL_JUNIT = """<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests"><testsuite name="pytest" errors="1" failures="3" skipped="0" tests="5" time="10.073"><testcase classname="" name="test_t003" time="0.000"><error message="collection failure">ImportError while importing test module '/tmp/ata/tests/test_t003.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/usr/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
/tmp/ata/tests/test_t003.py:1: in &lt;module&gt;
    from pricing import nothing_here
E   ImportError: cannot import name 'nothing_here' from 'pricing' (/workspace/repo/pricing.py)</error></testcase><testcase classname="test_t001" name="test_half" time="0.001" /><testcase classname="test_t002" name="test_negative" time="0.001"><failure message="Failed: DID NOT RAISE ValueError">/tmp/ata/tests/test_t002.py:4: in test_negative
    with pytest.raises(ValueError):
         ^^^^^^^^^^^^^^^^^^^^^^^^^
E   Failed: DID NOT RAISE ValueError</failure></testcase><testcase classname="test_t004" name="test_slow" time="10.001"><failure message="Failed: Timeout (&gt;10.0s) from pytest-timeout.">/tmp/ata/tests/test_t004.py:3: in test_slow
    time.sleep(60)
E   Failed: Timeout (&gt;10.0s) from pytest-timeout.</failure></testcase><testcase classname="test_t005" name="test_type" time="0.001"><failure message="TypeError: can't multiply sequence by non-int of type 'float'">/tmp/ata/tests/test_t005.py:3: in test_type
    apply_discount('a', 5)
pricing.py:5: in apply_discount
    return price * (1 - percent / 100)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   TypeError: can't multiply sequence by non-int of type 'float'</failure></testcase></testsuite></testsuites>"""

IDS = ["t001", "t002", "t003", "t004", "t005"]


def test_each_test_file_gets_one_result() -> None:
    results = parse_junit(REAL_JUNIT, IDS)
    assert {test_id: result.outcome for test_id, result in results.items()} == {
        "t001": "passed",
        "t002": "failed",
        "t003": "error",
        "t004": "failed",
        "t005": "failed",
    }
    assert generated_file_name("t001") == "test_t001.py"


def test_an_exception_inside_the_repository_is_located_there() -> None:
    result = parse_junit(REAL_JUNIT, IDS)["t005"]
    assert result.exc_type == "TypeError"
    assert result.message == "can't multiply sequence by non-int of type 'float'"
    frame = result.failing_frame
    assert frame is not None
    assert (frame.file, frame.line, frame.function) == ("pricing.py", 5, "apply_discount")
    assert is_repo_frame(frame) and not is_test_frame(frame)
    assert result.traceback_tail is not None and "apply_discount('a', 5)" in result.traceback_tail


def test_a_failed_check_is_located_in_the_generated_test() -> None:
    result = parse_junit(REAL_JUNIT, IDS)["t002"]
    assert (result.exc_type, result.message) == ("Failed", "DID NOT RAISE ValueError")
    frame = result.failing_frame
    assert frame is not None and frame.file == "<generated>/test_t002.py"
    assert is_test_frame(frame) and not is_repo_frame(frame)


def test_a_file_that_fails_to_import_is_an_error_with_its_cause() -> None:
    result = parse_junit(REAL_JUNIT, IDS)["t003"]
    assert result.outcome == "error"
    assert result.exc_type == "ImportError"
    assert result.failing_frame is not None and is_test_frame(result.failing_frame)


def test_a_per_test_timeout_is_recognised() -> None:
    result = parse_junit(REAL_JUNIT, IDS)["t004"]
    assert result.exc_type == "Timeout"


def test_a_bare_assert_is_an_assertion_error() -> None:
    xml = (
        '<testsuites><testsuite><testcase classname="test_t001" name="test_x">'
        '<failure message="assert 105.0 == 95">/tmp/ata/tests/test_t001.py:5: in test_x\n'
        "    assert apply_discount(100, -5) == 95\n"
        "E   assert 105.0 == 95\n"
        "E    +  where 105.0 = apply_discount(100, -5)</failure></testcase></testsuite></testsuites>"
    )
    result = parse_junit(xml, ["t001"])["t001"]
    assert (result.exc_type, result.message) == ("AssertionError", "assert 105.0 == 95")


def test_a_parametrized_test_takes_its_worst_case() -> None:
    xml = (
        "<testsuites><testsuite>"
        '<testcase classname="test_t001" name="test_x[1]" />'
        '<testcase classname="test_t001" name="test_x[2]"><failure message="assert 1 == 2">'
        "E   assert 1 == 2</failure></testcase>"
        '<testcase classname="test_t001" name="test_x[3]" />'
        "</testsuite></testsuites>"
    )
    assert parse_junit(xml, ["t001"])["t001"].outcome == "failed"


def test_a_test_with_no_result_is_an_error_not_a_pass() -> None:
    for xml in (None, "", "<not xml", "<testsuites></testsuites>"):
        result = parse_junit(xml, ["t001"])["t001"]
        assert (result.outcome, result.message) == ("error", NO_RESULT)


def test_a_tampered_file_with_a_doctype_is_refused() -> None:
    bomb = (
        '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
        '<testsuites><testsuite><testcase classname="test_t001" name="x" />'
        "</testsuite></testsuites>"
    )
    assert parse_junit(bomb, ["t001"])["t001"].outcome == "error"


def test_cases_from_files_we_did_not_send_are_ignored() -> None:
    xml = (
        '<testsuites><testsuite><testcase classname="tests.test_other" name="test_x" />'
        '<testcase classname="conftest" name="y" /></testsuite></testsuites>'
    )
    assert set(parse_junit(xml, ["t001"])) == {"t001"}


def test_long_tracebacks_keep_their_end() -> None:
    xml = (
        '<testsuites><testsuite><testcase classname="test_t001" name="test_x">'
        f'<failure message="ValueError: x">{"line\n" * 5000}E   ValueError: x</failure>'
        "</testcase></testsuite></testsuites>"
    )
    tail = parse_junit(xml, ["t001"], tail_bytes=200)["t001"].traceback_tail
    assert tail is not None and len(tail) <= 200 and tail.endswith("E   ValueError: x")


COVERAGE = {
    "files": {
        "pricing.py": {
            "executed_lines": [1, 4, 9, 11],
            "missing_lines": [10, 20],
            "executed_branches": [[9, 11]],
            "missing_branches": [[9, 10], [20, 21]],
        }
    }
}


def test_coverage_counts_only_the_targets_own_lines() -> None:
    snapshot = parse_coverage(json.dumps(COVERAGE), file="pricing.py", line_start=4, line_end=11)
    assert snapshot is not None
    assert snapshot.line_percent == 75.0  # lines 4, 9, 11 hit; 10 missed; 1 and 20 are outside
    assert snapshot.branch_percent == 50.0
    assert snapshot.missing_lines == (10,)


def test_missing_or_broken_coverage_is_none() -> None:
    for text in (
        None,
        "",
        "{not json",
        json.dumps({"files": {}}),
        json.dumps({"files": {"pricing.py": 3}}),
    ):
        assert parse_coverage(text, file="pricing.py", line_start=1, line_end=9) is None


def test_parse_baseline_failures_extracts_repo_and_collection_failures() -> None:
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        "<testsuites><testsuite>"
        '<testcase classname="tests.test_ok" name="test_pass" />'
        '<testcase classname="tests.test_ok" name="test_skip"><skipped message="s" /></testcase>'
        '<testcase classname="tests.test_db" name="test_connect">'
        '<failure message="FileNotFoundError: missing /etc/app.conf">'
        "tests/test_db.py:5: in test_connect\n"
        "    connect()\n"
        "src/app/db.py:12: in connect\n"
        "    open('/etc/app.conf')\n"
        "E   FileNotFoundError: missing /etc/app.conf"
        "</failure></testcase>"
        '<testcase classname="" name="tests.test_broken">'
        '<error message="collection failure">'
        "E   ModuleNotFoundError: No module named 'missing_dep'"
        "</error></testcase>"
        "</testsuite></testsuites>"
    )
    failures = parse_baseline_failures(xml)
    assert failures == (
        "tests.test_db::test_connect :: FileNotFoundError@src/app/db.py:connect:missing /etc/app.conf",
        "tests.test_broken :: ModuleNotFoundError:No module named '...'",
    )
