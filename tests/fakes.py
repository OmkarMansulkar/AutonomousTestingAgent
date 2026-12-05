"""Test doubles, so the whole workflow can run with no API key and no Docker.

* ``ScriptedChatModel`` replays a list of responses and records what it was asked.
* ``FakeSandbox`` returns canned build, pytest and probe results.
* ``FakeRepoIndex`` serves an in-memory dict of files.

They implement the same interfaces the real components do (``BaseChatModel``,
``Sandbox``, ``RepoIndex``) and are injected through ``RunContext``, so the code under
test cannot tell the difference.
"""

import ast
import fnmatch
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.messages.tool import ToolCall
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field, PrivateAttr

from ata.repo.ast_index import is_test_file
from ata.repo.index import Match, RepoAccessError, SourceSpan
from ata.sandbox.base import BuildResult, ProbeResult, PytestRun

# --------------------------------------------------------------------------- model


@dataclass(frozen=True)
class RecordedCall:
    messages: list[BaseMessage]
    tools: tuple[str, ...]
    """Names of the tools bound for this call; empty when none were bound."""
    tool_choice: str | None


class ScriptExhausted(AssertionError):
    """The code under test called the model more often than the test scripted."""


def tool_call(name: str, call_id: str | None = None, /, **args: Any) -> AIMessage:
    """An assistant message that calls one tool."""
    return AIMessage(content="", tool_calls=[ToolCall(name=name, args=args, id=call_id or name)])


class ScriptedChatModel(BaseChatModel):
    """A chat model that returns scripted responses in order.

    Each script entry is one model call:

    * a Pydantic object: returned as a call to a tool named after its class, which is how
      ``with_structured_output(ThatClass)`` receives a structured answer;
    * an ``AIMessage``: returned as is, for text answers and tool calls;
    * a ``str``: returned as a plain text answer;
    * an exception: raised, to exercise retries and error handling.

    Running out of script raises ``ScriptExhausted``, so an unexpected extra model call
    fails the test instead of passing silently.
    """

    script: list[Any] = Field(default_factory=list)
    input_tokens: int = 100
    output_tokens: int = 20

    _calls: list[RecordedCall] = PrivateAttr(default_factory=list)
    _cursor: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def calls(self) -> list[RecordedCall]:
        return self._calls

    @property
    def remaining(self) -> int:
        return len(self.script) - self._cursor

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        # BaseChatModel builds with_structured_output on top of bind_tools, so
        # implementing this one method gives the fake both features. The binding wraps
        # this same object, so the script position is shared with every bound copy.
        names = [convert_to_openai_tool(tool)["function"]["name"] for tool in tools]
        return self.bind(bound_tools=tuple(names), tool_choice=tool_choice)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._calls.append(
            RecordedCall(
                messages=list(messages),
                tools=tuple(kwargs.get("bound_tools", ())),
                tool_choice=kwargs.get("tool_choice"),
            )
        )
        entry = self._next_entry(messages)
        if isinstance(entry, BaseException):
            raise entry
        return ChatResult(generations=[ChatGeneration(message=self._as_message(entry))])

    def _next_entry(self, messages: list[BaseMessage]) -> Any:
        if self._cursor >= len(self.script):
            raise ScriptExhausted(
                f"model called {len(self._calls)} times but only {len(self.script)} "
                "responses were scripted"
            )
        entry = self.script[self._cursor]
        self._cursor += 1
        return entry

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop, None, **kwargs)

    def _as_message(self, entry: Any) -> AIMessage:
        usage = UsageMetadata(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.input_tokens + self.output_tokens,
        )
        if isinstance(entry, AIMessage):
            if entry.usage_metadata is not None:
                return entry
            return entry.model_copy(update={"usage_metadata": usage})
        if isinstance(entry, BaseModel):
            call = ToolCall(
                name=type(entry).__name__,
                args=entry.model_dump(mode="json"),
                id=f"call_{self._cursor}",
            )
            return AIMessage(content="", tool_calls=[call], usage_metadata=usage)
        if isinstance(entry, str):
            return AIMessage(content=entry, usage_metadata=usage)
        raise TypeError(f"cannot script a response of type {type(entry).__name__}")


class RoutedChatModel(ScriptedChatModel):
    """A chat model that picks its response by what the prompt contains.

    Parallel branches call a shared model in no guaranteed order, so a fixed script
    would hand answers to the wrong branch. Here each response has a key, and the
    first key found in the prompt text selects it. A prompt that matches no key fails
    the test.
    """

    routes: dict[str, Any] = Field(default_factory=dict)

    def _next_entry(self, messages: list[BaseMessage]) -> Any:
        text = "\n".join(str(message.content) for message in messages)
        for key, entry in self.routes.items():
            if key in text:
                return entry
        raise ScriptExhausted(f"no route matches the prompt; routes: {sorted(self.routes)}")


# ------------------------------------------------------------------------- sandbox


def junit_xml(outcomes: Mapping[str, str | tuple[str, str]]) -> str:
    """JUnit XML as pytest writes it, for the given test ids.

    Each value is ``"passed"``, or a pair of ``"failed"`` or ``"error"`` and the
    traceback text pytest would print for it.
    """
    cases = []
    for test_id, outcome in outcomes.items():
        if isinstance(outcome, str):
            cases.append(f'<testcase classname="test_{test_id}" name="test_it" time="0.001" />')
            continue
        kind, traceback = outcome
        tag = "failure" if kind == "failed" else "error"
        first = next((line[4:] for line in traceback.splitlines() if line.startswith("E   ")), "")
        cases.append(
            f'<testcase classname="test_{test_id}" name="test_it" time="0.001">'
            f"<{tag} message={quoteattr(first)}>{escape(traceback)}</{tag}></testcase>"
        )
    return (
        '<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests">'
        f'<testsuite name="pytest" tests="{len(cases)}">{"".join(cases)}</testsuite></testsuites>'
    )


def pytest_run(
    *,
    exit_code: int | None = 0,
    junit_xml: str | None = "<testsuites/>",
    coverage_json: str | None = None,
    timed_out: bool = False,
    log_tail: str = "",
) -> PytestRun:
    return PytestRun(
        exit_code=exit_code,
        timed_out=timed_out,
        junit_xml=junit_xml,
        coverage_json=coverage_json,
        log_tail=log_tail,
        log_path=None,
        duration_s=0.01,
    )


def probe_result(*, exit_code: int | None = 0, stdout: str = "", stderr: str = "") -> ProbeResult:
    return ProbeResult(
        exit_code=exit_code,
        timed_out=False,
        stdout_tail=stdout,
        stderr_tail=stderr,
        duration_s=0.01,
    )


@dataclass(frozen=True)
class SandboxCall:
    method: str
    args: dict[str, Any]


class FakeSandbox:
    """A sandbox that executes nothing.

    Results are served in order from the queues given at construction. When a queue is
    empty the call succeeds with an empty passing result, so a test only scripts the
    calls it cares about. An exception in the pytest queue is raised instead of
    returned, to play a sandbox that is itself broken. Every call is recorded in ``calls``.
    """

    def __init__(
        self,
        *,
        build: BuildResult | None = None,
        pytest_runs: Sequence[PytestRun | Exception] = (),
        probes: Sequence[ProbeResult] = (),
    ) -> None:
        self._build = build or BuildResult(
            ok=True, image="ata-env:fake", log_tail="", log_path=None, duration_s=0.01
        )
        self._pytest_runs = list(pytest_runs)
        self._probes = list(probes)
        self.calls: list[SandboxCall] = []

    async def build(self, snapshot_dir: Path) -> BuildResult:
        self.calls.append(SandboxCall("build", {"snapshot_dir": snapshot_dir}))
        return self._build

    async def run_pytest(
        self,
        image: str,
        *,
        test_files: Mapping[str, str] | None = None,
        node_ids: Sequence[str] = (),
        coverage_module: str | None = None,
        timeout_s: float | None = None,
    ) -> PytestRun:
        self.calls.append(
            SandboxCall(
                "run_pytest",
                {
                    "image": image,
                    "test_files": dict(test_files) if test_files is not None else None,
                    "node_ids": tuple(node_ids),
                    "coverage_module": coverage_module,
                    "timeout_s": timeout_s,
                },
            )
        )
        scripted = self._pytest_runs.pop(0) if self._pytest_runs else pytest_run()
        if isinstance(scripted, Exception):
            raise scripted
        return scripted

    async def run_probe(
        self, image: str, code: str, *, timeout_s: float | None = None
    ) -> ProbeResult:
        self.calls.append(
            SandboxCall("run_probe", {"image": image, "code": code, "timeout_s": timeout_s})
        )
        return self._probes.pop(0) if self._probes else probe_result()

    def calls_to(self, method: str) -> list[SandboxCall]:
        return [call for call in self.calls if call.method == method]


# --------------------------------------------------------------------------- index


class FakeRepoIndex:
    """A repository held in a dict of ``relative path -> source``.

    It parses Python files with ``ast`` and never imports them, the same rule the real
    index follows. Lookups are deliberately simple; the real index is tested on its own.
    """

    def __init__(self, files: Mapping[str, str] | None = None) -> None:
        self._files = dict(files or {})

    def list_dir(self, path: str = "") -> list[str]:
        prefix = self._normalise(path)
        prefix = f"{prefix}/" if prefix else ""
        names: set[str] = set()
        for file in self._files:
            if file.startswith(prefix):
                head, separator, _ = file[len(prefix) :].partition("/")
                names.add(f"{head}/" if separator else head)
        if not names and prefix:
            raise RepoAccessError(f"no such folder: {path}")
        return sorted(names)

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> SourceSpan:
        file = self._normalise(path)
        if file not in self._files:
            raise RepoAccessError(f"no such file: {path}")
        lines = self._files[file].splitlines()
        first = max(1, start)
        last = len(lines) if end is None else min(end, len(lines))
        return SourceSpan(file, first, last, "\n".join(lines[first - 1 : last]))

    def search_code(self, pattern: str, glob: str | None = None, limit: int = 30) -> list[Match]:
        regex = re.compile(pattern)
        matches: list[Match] = []
        for file in sorted(self._files):
            if glob is not None and not fnmatch.fnmatch(file, glob):
                continue
            for number, line in enumerate(self._files[file].splitlines(), start=1):
                if regex.search(line):
                    matches.append(Match(file, number, line))
                    if len(matches) >= limit:
                        return matches
        return matches

    def find_definition(self, symbol: str) -> list[SourceSpan]:
        name = symbol.rsplit(".", 1)[-1]
        spans: list[SourceSpan] = []
        for file in sorted(self._files):
            if not file.endswith(".py"):
                continue
            try:
                tree = ast.parse(self._files[file])
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                    and node.name == name
                ):
                    last = node.end_lineno or node.lineno
                    spans.append(self.read_file(file, node.lineno, last))
        return spans

    def find_callers(self, symbol: str) -> list[Match]:
        name = re.escape(symbol.rsplit(".", 1)[-1])
        return [
            match
            for match in self.search_code(rf"\b{name}\s*\(", limit=1000)
            if not re.match(rf"\s*(async\s+)?def\s+{name}\b", match.text)
        ]

    def find_tests(self, symbol: str) -> list[Match]:
        name = re.escape(symbol.rsplit(".", 1)[-1])
        return [
            match
            for match in self.search_code(rf"\b{name}\b", limit=1000)
            if is_test_file(match.file)
        ]

    def files(self) -> list[str]:
        return sorted(self._files)

    def python_files(self) -> list[str]:
        return [file for file in self.files() if file.endswith(".py")]

    def top_level_modules(self) -> set[str]:
        names: set[str] = set()
        for relative in self.python_files():
            parts = relative.split("/")
            if parts[0] == "src":
                parts = parts[1:]
            if not parts or is_test_file(relative):
                continue
            names.add(parts[0].removesuffix(".py"))
        return names - {"__init__", "setup", "conftest"}

    @staticmethod
    def _normalise(path: str) -> str:
        parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
        if path.startswith(("/", "\\")) or ".." in parts or re.match(r"^[A-Za-z]:", path):
            raise RepoAccessError(f"path leaves the snapshot: {path}")
        return "/".join(parts)
