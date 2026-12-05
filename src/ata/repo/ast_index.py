"""A repository index built by parsing, never by importing.

Every answer comes from reading files in the snapshot and parsing them with ``ast``.
Nothing from the repository is ever imported or executed on the host; execution happens
only in the sandbox. Every path is resolved inside the snapshot root and refused if it
would leave it.
"""

import ast
import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path

from ata.repo.index import Match, RepoAccessError, SourceSpan
from ata.repo.snapshot import IGNORED_DIRECTORIES
from ata.schemas import TargetRef

MAX_INDEXED_FILE_BYTES = 1_000_000


class TargetNotFoundError(LookupError):
    """The requested module or function does not exist in the snapshot."""


@dataclass(frozen=True)
class Definition:
    module: str
    qualname: str
    kind: str  # "function" or "class"
    span: SourceSpan
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


class AstRepoIndex:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._files: list[str] | None = None
        self._lines_cache: dict[str, list[str]] = {}
        self._trees: dict[str, ast.Module | None] = {}
        self._imports_cache: dict[str, set[str]] = {}
        self._definitions: list[Definition] | None = None

    # ------------------------------------------------------------ RepoIndex protocol

    def list_dir(self, path: str = "") -> list[str]:
        directory = self._resolve(path)
        if not directory.is_dir():
            raise RepoAccessError(f"no such folder: {path}")
        return sorted(
            f"{entry.name}/" if entry.is_dir() else entry.name for entry in directory.iterdir()
        )

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> SourceSpan:
        relative = self._relative(path)
        lines = self._lines(relative)
        first = max(1, start)
        last = len(lines) if end is None else min(end, len(lines))
        return SourceSpan(relative, first, last, "\n".join(lines[first - 1 : last]))

    def search_code(self, pattern: str, glob: str | None = None, limit: int = 30) -> list[Match]:
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid search pattern: {exc}") from exc
        matches: list[Match] = []
        for relative in self.files():
            if glob is not None and not fnmatch.fnmatch(relative, glob):
                continue
            for number, line in enumerate(self._lines(relative), start=1):
                if regex.search(line):
                    matches.append(Match(relative, number, line))
                    if len(matches) >= limit:
                        return matches
        return matches

    def find_definition(self, symbol: str) -> list[SourceSpan]:
        return [definition.span for definition in self.definitions(symbol)]

    def find_callers(self, symbol: str) -> list[Match]:
        """Call sites outside test files. Tests are reported by ``find_tests`` instead,
        because a call in a test is a different kind of evidence than a call in code."""
        name = _last_part(symbol)
        module_hint = _module_hint(symbol)
        matches: list[Match] = []
        for relative in self.python_files():
            if is_test_file(relative):
                continue
            tree = self._tree(relative)
            if tree is None:
                continue
            lines = self._lines(relative)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and _called_name(node.func) == name:
                    matches.append(Match(relative, node.lineno, lines[node.lineno - 1]))
        return self._rank_matches(matches, module_hint)

    def find_tests(self, symbol: str) -> list[Match]:
        word = re.compile(rf"\b{re.escape(_last_part(symbol))}\b")
        module_hint = _module_hint(symbol)
        matches = [
            Match(relative, number, line)
            for relative in self.python_files()
            if is_test_file(relative)
            for number, line in enumerate(self._lines(relative), start=1)
            if word.search(line)
        ]
        return self._rank_matches(matches, module_hint)

    # ------------------------------------------------------------------ beyond it

    def files(self) -> list[str]:
        """Every text file small enough to index, as sorted relative paths."""
        if self._files is None:
            found: list[str] = []
            for path in sorted(self._root.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    relative = path.relative_to(self._root)
                    if any(part in IGNORED_DIRECTORIES for part in relative.parts[:-1]):
                        continue
                    size = path.stat().st_size
                    if size <= MAX_INDEXED_FILE_BYTES and b"\0" not in path.read_bytes()[:4096]:
                        found.append(relative.as_posix())
            self._files = found
        return list(self._files)

    def python_files(self) -> list[str]:
        return [relative for relative in self.files() if relative.endswith(".py")]

    def top_level_modules(self) -> set[str]:
        """Importable top-level names of the repository, for both flat and ``src`` layouts."""
        names: set[str] = set()
        for relative in self.python_files():
            parts = relative.split("/")
            if parts[0] == "src":
                parts = parts[1:]
            if not parts or is_test_file(relative):
                continue
            names.add(parts[0].removesuffix(".py"))
        return names - {"__init__", "setup", "conftest"}

    def definitions(self, symbol: str | None = None) -> list[Definition]:
        """Functions, methods and classes, optionally only those a symbol names.

        A symbol matches by its full dotted path (``pkg.mod.Class.method``), by its
        qualified name (``Class.method``) or by its bare name (``method``).
        """
        if self._definitions is None:
            self._definitions = [
                definition
                for relative in self.python_files()
                for definition in self._definitions_in(relative)
            ]
        if symbol is None:
            return list(self._definitions)
        wanted = symbol.replace(":", ".")
        return [
            definition
            for definition in self._definitions
            if (full := f"{definition.module}.{definition.qualname}") == wanted
            or full.endswith(f".{wanted}")
        ]

    def resolve_target(self, target: TargetRef) -> TargetRef:
        """Fill in the file and line range of a ``module:qualname`` target."""
        found = [
            definition
            for definition in self.definitions()
            if definition.module == target.module and definition.qualname == target.qualname
        ]
        if not found:
            found = self._resolve_reexport(target)
        if not found:
            in_module = sorted(
                definition.qualname
                for definition in self.definitions()
                if definition.module == target.module and definition.kind == "function"
            )
            hint = (
                f"functions in {target.module}: {', '.join(in_module)}"
                if in_module
                else f"no module named {target.module} in the repository"
            )
            raise TargetNotFoundError(f"cannot find {target.display} ({hint})")
        definition = found[0]
        if definition.kind != "function":
            raise TargetNotFoundError(
                f"{target.display} is a class; give one of its methods as {target.display}.<method>"
            )
        return target.model_copy(
            update={
                "file": definition.span.file,
                "line_start": definition.span.line_start,
                "line_end": definition.span.line_end,
            }
        )

    def imported_modules(self, relative: str) -> set[str]:
        """Module names imported by ``relative``, resolving relative imports statically."""
        if relative in self._imports_cache:
            return set(self._imports_cache[relative])
        tree = self._tree(relative)
        if tree is None:
            self._imports_cache[relative] = set()
            return set()
        current_mod = module_name(relative)
        is_init = relative.endswith("/__init__.py") or relative == "__init__.py"
        package_parts = current_mod.split(".") if is_init else current_mod.split(".")[:-1]
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_import_base(package_parts, node.module, node.level)
                if base:
                    imported.add(base)
                    for alias in node.names:
                        if alias.name != "*":
                            imported.add(f"{base}.{alias.name}")
        self._imports_cache[relative] = imported
        return set(imported)

    # ------------------------------------------------------------------- internals

    def _resolve(self, path: str) -> Path:
        normalised = path.replace("\\", "/")
        parts = [part for part in normalised.split("/") if part not in ("", ".")]
        if normalised.startswith("/") or re.match(r"^[A-Za-z]:", normalised) or ".." in parts:
            raise RepoAccessError(f"path leaves the snapshot: {path}")
        resolved = self._root.joinpath(*parts).resolve()
        if resolved != self._root and self._root not in resolved.parents:
            raise RepoAccessError(f"path leaves the snapshot: {path}")
        return resolved

    def _relative(self, path: str) -> str:
        resolved = self._resolve(path)
        if not resolved.is_file():
            raise RepoAccessError(f"no such file: {path}")
        return resolved.relative_to(self._root).as_posix()

    def _lines(self, relative: str) -> list[str]:
        if relative not in self._lines_cache:
            text = (self._root / relative).read_text(encoding="utf-8", errors="replace")
            self._lines_cache[relative] = text.splitlines()
        return self._lines_cache[relative]

    def _resolve_reexport(self, target: TargetRef) -> list[Definition]:
        """Follow ``from .sub import sym`` in ``__init__.py`` packages when resolving targets."""
        init_candidates = [
            relative
            for relative in self.python_files()
            if (relative.endswith("/__init__.py") or relative == "__init__.py")
            and module_name(relative) == target.module
        ]
        if not init_candidates:
            return []
        root_name, _, tail = target.qualname.partition(".")
        for init_file in init_candidates:
            tree = self._tree(init_file)
            if tree is None:
                continue
            pkg_parts = target.module.split(".") if target.module else []
            for node in tree.body:
                if not isinstance(node, ast.ImportFrom):
                    continue
                base = _resolve_import_base(pkg_parts, node.module, node.level)
                if not base:
                    continue
                for alias in node.names:
                    exported_as = alias.asname or alias.name
                    if exported_as != root_name:
                        continue
                    source_qualname = f"{alias.name}.{tail}" if tail else alias.name
                    direct = [
                        d
                        for d in self.definitions()
                        if d.module == base and d.qualname == source_qualname
                    ]
                    if direct:
                        return direct
                    submodule = f"{base}.{alias.name}"
                    if tail:
                        sub_matches = [
                            d
                            for d in self.definitions()
                            if d.module == submodule and d.qualname == tail
                        ]
                        if sub_matches:
                            return sub_matches
        return []

    def _rank_matches(self, matches: list[Match], module_hint: str | None) -> list[Match]:
        if not module_hint:
            return sorted(matches, key=lambda match: (match.file, match.line))
        top_pkg = module_hint.split(".")[0]

        def key(match: Match) -> tuple[int, str, int]:
            file_mod = module_name(match.file)
            if file_mod == module_hint:
                tier = 0
            else:
                imports = self.imported_modules(match.file)
                if module_hint in imports or any(
                    imp == top_pkg or imp.startswith(f"{module_hint}.") for imp in imports
                ):
                    tier = 1
                elif file_mod.split(".")[0] == top_pkg:
                    tier = 2
                else:
                    tier = 3
            return (tier, match.file, match.line)

        return sorted(matches, key=key)

    def _tree(self, relative: str) -> ast.Module | None:
        if relative not in self._trees:
            try:
                source = (self._root / relative).read_text(encoding="utf-8", errors="replace")
                self._trees[relative] = ast.parse(source)
            except (SyntaxError, ValueError):
                self._trees[relative] = None  # a file that does not parse is simply not indexed
        return self._trees[relative]

    def _definitions_in(self, relative: str) -> list[Definition]:
        tree = self._tree(relative)
        if tree is None:
            return []
        module = module_name(relative)
        found: list[Definition] = []

        def visit(body: list[ast.stmt], prefix: str) -> None:
            for node in body:
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    qualname = f"{prefix}{node.name}"
                    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                    last = node.end_lineno or node.lineno
                    kind = "class" if isinstance(node, ast.ClassDef) else "function"
                    span = self.read_file(relative, first, last)
                    found.append(Definition(module, qualname, kind, span, node))
                    if isinstance(node, ast.ClassDef):
                        visit(node.body, f"{qualname}.")

        visit(tree.body, "")
        return found


def module_name(relative: str) -> str:
    """``src/pkg/mod.py`` and ``pkg/mod.py`` are both the module ``pkg.mod``."""
    parts = relative.removesuffix(".py").split("/")
    if parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def is_test_file(relative: str) -> bool:
    parts = relative.split("/")
    name = parts[-1]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or any(part in ("tests", "test") for part in parts[:-1])
    )


def _last_part(symbol: str) -> str:
    return re.split(r"[.:]", symbol)[-1]


def _module_hint(symbol: str) -> str | None:
    if ":" in symbol:
        return symbol.split(":", 1)[0] or None
    parts = symbol.split(".")
    if len(parts) <= 1:
        return None
    # Heuristic for dotted spellings like `pkg.mod.func` or `pkg.mod.Class.method`:
    # uppercase segments belong to classes rather than module names.
    mod_parts: list[str] = []
    for part in parts[:-1]:
        if part and part[0].isupper():
            break
        mod_parts.append(part)
    return ".".join(mod_parts) if mod_parts else None


def _resolve_import_base(package_parts: list[str], module: str | None, level: int) -> str | None:
    if level == 0:
        return module
    if level - 1 > len(package_parts):
        return None
    prefix = package_parts[: len(package_parts) - (level - 1)]
    suffix = module.split(".") if module else []
    combined = [*prefix, *suffix]
    return ".".join(combined) if combined else None


def _called_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None
