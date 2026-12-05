import pytest

from ata.sandbox.policy import check_test_policy, code_fingerprint, parse_declared_packages

GOOD = """
import math
import pytest
from pricing import apply_discount


def test_half():
    assert apply_discount(100, 50) == pytest.approx(50)
"""


def problems(code: str) -> list[str]:
    return check_test_policy(code, target_packages={"pricing"})


def test_a_plain_test_of_the_target_is_accepted() -> None:
    assert problems(GOOD) == []


def test_parametrized_tests_and_helpers_are_accepted() -> None:
    code = """
import pytest
from pricing import apply_discount

CASES = [(100, 50, 50), (80, 25, 60)]

def expected(price, percent):
    return price - price * percent / 100

@pytest.mark.parametrize("price, percent, result", CASES)
def test_cases(price, percent, result):
    assert apply_discount(price, percent) == pytest.approx(result)
"""
    assert problems(code) == []


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("def test_x(:\n    pass", "does not parse"),
        ("import pytest\ndef test_x():\n    assert True", "does not import the code under test"),
        ("import requests\nfrom pricing import f\ndef test_x():\n    f()", "imports requests"),
        ("import subprocess\nfrom pricing import f\ndef test_x():\n    f()", "imports subprocess"),
        (
            "from socket import socket\nfrom pricing import f\ndef test_x():\n    f()",
            "imports socket",
        ),
        ("from . import helper\nfrom pricing import f\ndef test_x():\n    f()", "relative import"),
        ("from pricing import f\ndef test_x():\n    eval('f()')", "calls eval"),
        ("import os\nfrom pricing import f\ndef test_x():\n    os.system('ls')", "calls os.system"),
        (
            "from pricing import f\ndef test_x():\n    open('out.txt', 'w').write(f())",
            "writes a file",
        ),
        (
            "from pathlib import Path\nfrom pricing import f\ndef test_x():\n    Path('o').write_text(f())",
            "writes a file",
        ),
        (
            "import pytest\nfrom pricing import f\n@pytest.mark.skip\ndef test_x():\n    f()",
            "pytest skip",
        ),
        (
            "import pytest\nfrom pricing import f\n@pytest.mark.xfail\ndef test_x():\n    f()",
            "pytest xfail",
        ),
        ("from pricing import f\ndef helper():\n    f()", "exactly one test function, found 0"),
        ("from pricing import f\ndef test_a():\n    f()\ndef test_b():\n    f()", "found 2"),
    ],
)
def test_unacceptable_tests_are_rejected_with_the_reason(code: str, expected: str) -> None:
    found = problems(code)
    assert any(expected in problem for problem in found), found


def test_writing_under_tmp_path_is_allowed() -> None:
    code = """
from pricing import export

def test_export(tmp_path):
    target = tmp_path / "out.csv"
    target.write_text("a,b")
    with open(target, "a") as handle:
        handle.write(export())
"""
    assert problems(code) == []


def test_reading_a_file_is_allowed() -> None:
    assert problems("from pricing import f\ndef test_x():\n    open('data.txt').read(); f()") == []


def test_each_problem_is_reported_once() -> None:
    code = "from pricing import f\ndef test_x():\n    eval('1'); eval('2'); f()"
    assert problems(code).count("calls eval") == 1


def test_fingerprint_ignores_layout_comments_and_the_tests_name() -> None:
    first = "from pricing import f\n\ndef test_one():\n    assert f(1) == 2\n"
    same = "from pricing import f\n# a comment\ndef test_other():\n    assert f(1) == 2"
    different = "from pricing import f\n\ndef test_one():\n    assert f(1) == 3\n"
    assert code_fingerprint(first) == code_fingerprint(same)
    assert code_fingerprint(first) != code_fingerprint(different)


def test_policy_allows_sibling_and_declared_packages_while_requiring_target() -> None:
    allowed = parse_declared_packages(
        pyproject_text='[project]\nname = "shop"\ndependencies = ["pydantic>=2.0", "PyYAML==6.0"]\n',
        requirements_text="# comment\n-e .\npython-dateutil>=2.8\n",
    )
    assert {"pydantic", "yaml", "dateutil"} <= allowed

    code = (
        "import yaml\n"
        "from helpers import clean\n"
        "from pricing import apply_discount\n\n"
        "def test_with_deps():\n"
        "    assert apply_discount(clean(100), 10) == 90\n"
    )
    assert (
        check_test_policy(code, target_packages={"pricing"}, allowed_packages=allowed | {"helpers"})
        == []
    )
    # Still requires importing the target package itself.
    only_helper = "from helpers import clean\ndef test_x():\n    clean(1)\n"
    assert any(
        "does not import the code under test" in p
        for p in check_test_policy(
            only_helper, target_packages={"pricing"}, allowed_packages={"helpers"}
        )
    )
