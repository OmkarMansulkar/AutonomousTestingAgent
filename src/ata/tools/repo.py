"""Read-only repository tools wrapping ``RepoIndex``.

Every output that carries repository content is wrapped in ``<data-TOKEN>`` delimiters
and capped at ``tool_result_max_bytes`` so a large file cannot overflow the context
window or smuggle instructions.
"""

import re

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from ata.prompts import number_lines, wrap_data
from ata.repo.index import RepoAccessError, RepoIndex

MAX_SEARCH_LIMIT = 50


class _StrictToolInput(BaseModel):
    """Reject unknown tool arguments instead of silently falling back to defaults."""

    model_config = ConfigDict(extra="forbid")


class _ListDirInput(_StrictToolInput):
    path: str = Field(default="", description="Repository-relative folder path.")


class _ReadFileInput(_StrictToolInput):
    path: str = Field(description="Repository-relative file path.")
    start: int = Field(default=1, description="1-based first line number to read.")
    end: int | None = Field(default=None, description="1-based inclusive last line number.")


class _SearchCodeInput(_StrictToolInput):
    pattern: str = Field(description="Regular expression to search for.")
    glob: str | None = Field(
        default=None, description="Optional file glob filter, e.g. 'src/**/*.py'."
    )
    limit: int = Field(default=30, description="Maximum number of matching lines (1-50).")


class _SymbolInput(_StrictToolInput):
    symbol: str = Field(description="Function, method, or class name (optionally dotted).")


def cap_tool_result(text: str, max_bytes: int) -> str:
    """Truncate ``text`` so its UTF-8 encoding is at most ``max_bytes`` bytes."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    marker = f"\n[... truncated; showing start of {len(encoded)} bytes ...]"
    marker_bytes = marker.encode("utf-8")
    if max_bytes <= len(marker_bytes):
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - len(marker_bytes)
    prefix = encoded[:budget].decode("utf-8", errors="ignore")
    return prefix + marker


def wrap_bounded_data(
    text: str,
    *,
    token: str,
    label: str,
    source: str | None = None,
    max_bytes: int,
) -> str:
    """Wrap ``text`` in data delimiters while keeping the total size within ``max_bytes``."""
    overhead = len(wrap_data("", token=token, label=label, source=source).encode("utf-8"))
    if max_bytes <= overhead:
        return cap_tool_result(wrap_data(text, token=token, label=label, source=source), max_bytes)
    bounded = cap_tool_result(text, max_bytes - overhead)
    return wrap_data(bounded, token=token, label=label, source=source)


def make_repo_tools(index: RepoIndex, *, token: str, max_bytes: int) -> list[BaseTool]:
    """Build read-only tools bound to one ``RepoIndex`` snapshot."""

    def wrap(text: str, *, label: str, source: str | None = None) -> str:
        return wrap_bounded_data(text, token=token, label=label, source=source, max_bytes=max_bytes)

    @tool(args_schema=_ListDirInput)
    def list_dir(path: str = "") -> str:
        """List files and folders inside a repository folder (folders end with '/')."""
        try:
            entries = index.list_dir(path)
        except RepoAccessError as exc:
            return f"Error listing {path or '.'}: {exc}"
        body = "\n".join(entries) if entries else "(empty folder)"
        return wrap(body, label="dir", source=path or ".")

    @tool(args_schema=_ReadFileInput)
    def read_file(path: str, start: int = 1, end: int | None = None) -> str:
        """Read 1-based inclusive line range ``start..end`` of a repository file."""
        if end is not None and end < max(1, start):
            return f"Invalid line range: end ({end}) must be >= start ({max(1, start)})."
        try:
            span = index.read_file(path, start, end)
        except RepoAccessError as exc:
            return f"Error reading {path}: {exc}"
        numbered = number_lines(span.text, span.line_start) if span.text else "(empty)"
        return wrap(
            numbered,
            label="file",
            source=f"{span.file} lines {span.line_start}-{span.line_end}",
        )

    @tool(args_schema=_SearchCodeInput)
    def search_code(pattern: str, glob: str | None = None, limit: int = 30) -> str:
        """Search repository text files for lines matching a regex ``pattern``."""
        bounded_limit = max(1, min(limit, MAX_SEARCH_LIMIT))
        try:
            matches = index.search_code(pattern, glob=glob, limit=bounded_limit)
        except (ValueError, re.error) as exc:
            return f"Invalid search pattern: {exc}"
        if not matches:
            return f"No matches found for {pattern!r}."
        body = "\n".join(f"{m.file}:{m.line}: {m.text}" for m in matches)
        return wrap(body, label="search", source=pattern)

    @tool(args_schema=_SymbolInput)
    def find_definition(symbol: str) -> str:
        """Find where a function, method, or class is defined in the repository."""
        spans = index.find_definition(symbol)
        if not spans:
            return f"No definition found for {symbol!r}."
        chunks = [
            f"=== {span.file} lines {span.line_start}-{span.line_end} ===\n"
            f"{number_lines(span.text, span.line_start)}"
            for span in spans
        ]
        return wrap("\n\n".join(chunks), label="definition", source=symbol)

    @tool(args_schema=_SymbolInput)
    def find_callers(symbol: str) -> str:
        """Find non-test call sites of a function or method in the repository."""
        matches = index.find_callers(symbol)
        if not matches:
            return f"No callers found for {symbol!r}."
        body = "\n".join(f"{m.file}:{m.line}: {m.text}" for m in matches)
        return wrap(body, label="callers", source=symbol)

    @tool(args_schema=_SymbolInput)
    def find_tests(symbol: str) -> str:
        """Find existing repository test lines referencing ``symbol``."""
        matches = index.find_tests(symbol)
        if not matches:
            return f"No existing tests found for {symbol!r}."
        body = "\n".join(f"{m.file}:{m.line}: {m.text}" for m in matches)
        return wrap(body, label="tests", source=symbol)

    return [list_dir, read_file, search_code, find_definition, find_callers, find_tests]
