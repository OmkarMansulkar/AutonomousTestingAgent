"""The repository index contract.

The index answers questions about a snapshot of the repository by reading and parsing
its files. It never imports or executes them: the host only parses, and all execution
happens in the sandbox. The agents' read-only tools are thin wrappers over this
protocol, which is also what lets unit tests swap in an in-memory fake.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class SourceSpan:
    file: str
    line_start: int
    line_end: int
    text: str


@dataclass(frozen=True)
class Match:
    file: str
    line: int
    text: str


class RepoAccessError(LookupError):
    """A path is outside the snapshot or does not exist in it."""


@runtime_checkable
class RepoIndex(Protocol):
    """Read-only access to one snapshot. Paths are relative to the snapshot root, use
    forward slashes, and may never escape the root."""

    def list_dir(self, path: str = "") -> list[str]:
        """Names directly inside a folder; folders end with ``/``."""
        ...

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> SourceSpan:
        """Lines ``start`` to ``end`` of a file, 1-based and inclusive."""
        ...

    def search_code(self, pattern: str, glob: str | None = None, limit: int = 30) -> list[Match]:
        """Lines matching a regular expression, optionally only in files matching ``glob``."""
        ...

    def find_definition(self, symbol: str) -> list[SourceSpan]:
        """Where a function, method or class is defined, with its source."""
        ...

    def find_callers(self, symbol: str) -> list[Match]:
        """Call sites of a function or method."""
        ...

    def find_tests(self, symbol: str) -> list[Match]:
        """Existing tests that reference the symbol."""
        ...

    def files(self) -> list[str]:
        """Relative paths of every indexed text file in the snapshot."""
        ...

    def python_files(self) -> list[str]:
        """Relative paths of every Python source file in the snapshot."""
        ...

    def top_level_modules(self) -> set[str]:
        """Importable top-level package and module names in the snapshot."""
        ...
