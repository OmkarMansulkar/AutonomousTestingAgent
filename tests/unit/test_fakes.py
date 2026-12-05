"""The fakes are what every later unit test stands on, so they are tested too."""

from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import tool
from pydantic import BaseModel

from ata.repo.index import RepoAccessError, RepoIndex
from ata.sandbox.base import BuildResult, Sandbox
from tests.fakes import (
    FakeRepoIndex,
    FakeSandbox,
    ScriptedChatModel,
    ScriptExhausted,
    probe_result,
    pytest_run,
    tool_call,
)


class Answer(BaseModel):
    """A structured answer."""

    verdict: str
    score: int


def structured(model: ScriptedChatModel) -> Runnable[LanguageModelInput, dict[str, Any]]:
    """with_structured_output(include_raw=True) returns a dict; its declared type is wider."""
    runnable = model.with_structured_output(Answer, include_raw=True)
    return cast(Runnable[LanguageModelInput, dict[str, Any]], runnable)


@tool
def read_file(path: str) -> str:
    """Read a file."""
    return path


async def test_structured_output_round_trips_with_the_raw_message() -> None:
    model = ScriptedChatModel(
        script=[Answer(verdict="bug", score=3)], input_tokens=40, output_tokens=8
    )
    result = await structured(model).ainvoke("judge this")

    assert result["parsed"] == Answer(verdict="bug", score=3)
    assert result["parsing_error"] is None
    assert result["raw"].usage_metadata == {
        "input_tokens": 40,
        "output_tokens": 8,
        "total_tokens": 48,
    }
    assert model.calls[0].tools == ("Answer",)
    assert model.calls[0].messages == [HumanMessage("judge this")]


async def test_an_invalid_structured_answer_surfaces_as_a_parsing_error() -> None:
    # What a model does when it ignores the schema; call_structured will re-ask on this.
    model = ScriptedChatModel(script=[tool_call("Answer", verdict="bug")])
    result = await structured(model).ainvoke("judge this")
    assert result["parsed"] is None
    assert result["parsing_error"] is not None


async def test_tool_calls_and_text_are_replayed_in_order() -> None:
    model = ScriptedChatModel(script=[tool_call("read_file", "call-1", path="a.py"), "done"])
    bound = model.bind_tools([read_file])

    first = await bound.ainvoke("look around")
    assert first.tool_calls == [
        {"name": "read_file", "args": {"path": "a.py"}, "id": "call-1", "type": "tool_call"}
    ]
    second = await bound.ainvoke("and now?")
    assert second.content == "done" and second.tool_calls == []
    assert [call.tools for call in model.calls] == [("read_file",), ("read_file",)]
    assert model.remaining == 0


async def test_a_scripted_exception_is_raised_and_the_script_moves_on() -> None:
    model = ScriptedChatModel(script=[TimeoutError("slow"), "recovered"])
    with pytest.raises(TimeoutError):
        await model.ainvoke("first try")
    assert (await model.ainvoke("second try")).content == "recovered"


async def test_an_unscripted_call_fails_loudly() -> None:
    model = ScriptedChatModel(script=["only one"])
    await model.ainvoke("one")
    with pytest.raises(ScriptExhausted, match="called 2 times but only 1"):
        await model.ainvoke("two")


def test_the_sync_path_works_too() -> None:
    model = ScriptedChatModel(script=[AIMessage(content="hi")])
    assert model.invoke("hello").content == "hi"


async def test_fake_sandbox_serves_scripted_results_then_defaults_and_records_calls() -> None:
    failing = pytest_run(exit_code=1, junit_xml="<testsuites failures='1'/>")
    sandbox = FakeSandbox(pytest_runs=[failing], probes=[probe_result(stdout="42")])
    assert isinstance(sandbox, Sandbox)

    built = await sandbox.build(Path("snapshot"))
    assert built.ok and built.image == "ata-env:fake"

    first = await sandbox.run_pytest("ata-env:fake", test_files={"test_a.py": "..."}, timeout_s=5)
    second = await sandbox.run_pytest("ata-env:fake")
    assert first is failing
    assert second.exit_code == 0, "an unscripted run passes"
    assert (await sandbox.run_probe("ata-env:fake", "print(6 * 7)")).stdout_tail == "42"

    assert [call.method for call in sandbox.calls] == [
        "build",
        "run_pytest",
        "run_pytest",
        "run_probe",
    ]
    assert sandbox.calls_to("run_pytest")[0].args["test_files"] == {"test_a.py": "..."}
    assert sandbox.calls_to("run_pytest")[1].args["test_files"] is None, (
        "None means the baseline run"
    )


async def test_fake_sandbox_can_fail_the_build() -> None:
    broken = BuildResult(ok=False, image=None, log_tail="pip failed", log_path=None, duration_s=1)
    assert (await FakeSandbox(build=broken).build(Path("snapshot"))).ok is False


REPO = {
    "widgets/pricing.py": (
        "def apply_discount(price, percent):\n"
        '    """Return price reduced by percent."""\n'
        "    return price * (1 - percent / 100)\n"
        "\n"
        "class Cart:\n"
        "    def total(self):\n"
        "        return apply_discount(self.subtotal, 10)\n"
    ),
    "widgets/__init__.py": "",
    "tests/test_pricing.py": (
        "from widgets.pricing import apply_discount\n"
        "\n"
        "def test_ten_percent():\n"
        "    assert apply_discount(100, 10) == 90\n"
    ),
    "README.md": "Call apply_discount(price, percent).\n",
}


def test_fake_index_lists_reads_and_searches() -> None:
    index = FakeRepoIndex(REPO)
    assert isinstance(index, RepoIndex)

    assert index.list_dir() == ["README.md", "tests/", "widgets/"]
    assert index.list_dir("widgets") == ["__init__.py", "pricing.py"]

    span = index.read_file("widgets/pricing.py", 2, 3)
    assert (span.line_start, span.line_end) == (2, 3)
    assert span.text.splitlines()[1] == "    return price * (1 - percent / 100)"

    hits = index.search_code(r"percent / 100", glob="widgets/*.py")
    assert [(hit.file, hit.line) for hit in hits] == [("widgets/pricing.py", 3)]
    assert len(index.search_code("apply_discount", limit=2)) == 2


def test_fake_index_finds_definitions_callers_and_tests() -> None:
    index = FakeRepoIndex(REPO)

    (definition,) = index.find_definition("widgets.pricing.apply_discount")
    assert (definition.file, definition.line_start, definition.line_end) == (
        "widgets/pricing.py",
        1,
        3,
    )
    assert index.find_definition("Cart.total")[0].line_start == 6

    callers = {(hit.file, hit.line) for hit in index.find_callers("apply_discount")}
    assert ("widgets/pricing.py", 7) in callers
    assert ("widgets/pricing.py", 1) not in callers, "the definition is not a call site"

    assert {hit.file for hit in index.find_tests("apply_discount")} == {"tests/test_pricing.py"}


@pytest.mark.parametrize(
    "path", ["../secrets.txt", "/etc/passwd", "widgets/../../x", "C:\\Users\\x"]
)
def test_fake_index_refuses_paths_outside_the_snapshot(path: str) -> None:
    with pytest.raises(RepoAccessError, match="leaves the snapshot"):
        FakeRepoIndex(REPO).read_file(path)


def test_fake_index_reports_missing_files_and_folders() -> None:
    index = FakeRepoIndex(REPO)
    with pytest.raises(RepoAccessError, match="no such file"):
        index.read_file("widgets/missing.py")
    with pytest.raises(RepoAccessError, match="no such folder"):
        index.list_dir("nowhere")
