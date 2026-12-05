"""Choose, by rule, which parts of the repository a model gets to see.

This is the *fixed* way of exploring: no model decides what to read. Starting from the
target, code collects the places most likely to say what the target is meant to do, in
a fixed order of usefulness, and stops when a size budget is reached:

1. the target itself;
2. the top of its module (module docstring, imports, constants);
3. its class, when the target is a method;
4. existing tests that mention it;
5. the places that call it;
6. the repository functions it calls.

The explorer agent of Phase 7 replaces this with a model that chooses what to read, and
this version stays as the baseline that agent has to beat.
"""

import ast
import builtins
import textwrap
from dataclasses import dataclass
from typing import Literal

from ata.prompts import number_lines, wrap_data
from ata.repo.ast_index import AstRepoIndex, module_name
from ata.repo.index import RepoAccessError, RepoIndex, SourceSpan
from ata.schemas import ContextPack, SourceRef, TargetRef

BlockKind = Literal["target", "module_top", "class", "existing_test", "caller", "callee"]

MODULE_TOP_LINES = 40
CLASS_LINES = 60
CALLEE_LINES = 60
WINDOW = 6  # lines of context kept around a call site or a test line
MAX_PER_KIND = 6


@dataclass(frozen=True)
class ContextBlock:
    kind: BlockKind
    span: SourceSpan


def seed_context(index: RepoIndex, target: TargetRef, *, max_chars: int) -> list[ContextBlock]:
    """The blocks to show for a target, most useful first, within ``max_chars``."""
    if target.file is None or target.line_start is None or target.line_end is None:
        raise ValueError(f"target {target.display} has not been located in the repository")
    target_span = index.read_file(target.file, target.line_start, target.line_end)

    candidates: list[ContextBlock] = [ContextBlock("target", target_span)]
    # For a method, show the part of its class above it: the class docstring and
    # __init__ usually say what the object holds.
    code_start = target.line_start
    if "." in target.qualname:
        owner = target.qualname.rsplit(".", 1)[0]
        for span in index.find_definition(f"{target.module}.{owner}")[:1]:
            if span.file == target.file and span.line_start < target.line_start:
                last = min(target.line_start - 1, span.line_start + CLASS_LINES - 1)
                head = index.read_file(target.file, span.line_start, last)
                candidates.append(ContextBlock("class", head))
                code_start = span.line_start
    if code_start > 1:
        top = index.read_file(target.file, 1, min(MODULE_TOP_LINES, code_start - 1))
        candidates.append(ContextBlock("module_top", top))

    qualified = f"{target.module}.{target.qualname}"
    tests = [(match.file, match.line) for match in index.find_tests(qualified)]
    candidates += [ContextBlock("existing_test", span) for span in _windows(index, tests)]
    callers = [(match.file, match.line) for match in index.find_callers(qualified)]
    candidates += [ContextBlock("caller", span) for span in _windows(index, callers)]
    imported = index.imported_modules(target.file) if isinstance(index, AstRepoIndex) else set()
    for callee in _called_names(target_span.text)[: MAX_PER_KIND * 2]:
        best = _pick_callee(
            index.find_definition(callee),
            target=target,
            imported=imported,
        )
        if best is not None:
            candidates.append(ContextBlock("callee", _head(index, best, CALLEE_LINES)))

    chosen: list[ContextBlock] = []
    used = 0
    per_kind: dict[str, int] = {}
    for block in candidates:
        size = len(block.span.text)
        if per_kind.get(block.kind, 0) >= MAX_PER_KIND:
            continue
        # The target is always included, even when it alone exceeds the budget.
        if block.kind != "target" and used + size > max_chars:
            continue
        if _overlaps(block, chosen):
            continue
        chosen.append(block)
        used += size
        per_kind[block.kind] = per_kind.get(block.kind, 0) + 1
    return chosen


def render_context(blocks: list[ContextBlock], *, token: str) -> str:
    """The blocks as prompt text: line-numbered source inside data delimiters."""
    return "\n\n".join(
        wrap_data(
            number_lines(block.span.text, block.span.line_start),
            token=token,
            label=block.kind,
            source=f"{block.span.file} lines {block.span.line_start}-{block.span.line_end}",
        )
        for block in blocks
    )


def build_context_pack(blocks: list[ContextBlock]) -> ContextPack:
    """What state remembers of the context: where the text is, not the text itself."""
    refs = tuple(
        SourceRef(
            file=block.span.file,
            line_start=block.span.line_start,
            line_end=block.span.line_end,
            reason=block.kind,
        )
        for block in blocks
    )
    # Four characters per token is a rough rule of thumb, good enough for budgeting.
    return ContextPack(refs=refs, token_estimate=sum(len(b.span.text) for b in blocks) // 4)


def _head(index: RepoIndex, span: SourceSpan, limit: int) -> SourceSpan:
    if span.line_end - span.line_start + 1 <= limit:
        return span
    return index.read_file(span.file, span.line_start, span.line_start + limit - 1)


def _pick_callee(
    spans: list[SourceSpan], *, target: TargetRef, imported: set[str]
) -> SourceSpan | None:
    """Choose the most likely callee definition across a multi-file repository."""
    candidates = [
        span for span in spans if (span.file, span.line_start) != (target.file, target.line_start)
    ]
    if not candidates:
        return None
    top_pkg = target.module.split(".")[0]

    def rank(span: SourceSpan) -> tuple[int, str, int]:
        if span.file == target.file:
            tier = 0
        else:
            mod = module_name(span.file)
            if mod in imported or any(imp.startswith(f"{mod}.") for imp in imported):
                tier = 1
            elif mod.split(".")[0] == top_pkg:
                tier = 2
            else:
                tier = 3
        return (tier, span.file, span.line_start)

    return min(candidates, key=rank)


def _windows(index: RepoIndex, places: list[tuple[str, int]]) -> list[SourceSpan]:
    """Turn (file, line) hits into merged ranges, preserving file priority order."""
    by_file: dict[str, list[int]] = {}
    for file, line in places:
        by_file.setdefault(file, []).append(line)
    ranges: list[tuple[str, int, int]] = []
    for file, lines in by_file.items():
        for line in sorted(set(lines)):
            first, last = max(1, line - WINDOW), line + WINDOW
            if ranges and ranges[-1][0] == file and first <= ranges[-1][2] + 1:
                ranges[-1] = (file, ranges[-1][1], max(ranges[-1][2], last))
            else:
                ranges.append((file, first, last))
    spans: list[SourceSpan] = []
    for file, first, last in ranges:
        try:
            spans.append(index.read_file(file, first, last))
        except RepoAccessError:
            continue
    return spans


def _called_names(source: str) -> list[str]:
    """Names the target calls that are not Python builtins, in order of first use."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return []
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            called = node.func
            name = (
                called.id
                if isinstance(called, ast.Name)
                else called.attr
                if isinstance(called, ast.Attribute)
                else None
            )
            if name and not hasattr(builtins, name) and name not in names:
                names.append(name)
    return names


def _overlaps(block: ContextBlock, chosen: list[ContextBlock]) -> bool:
    return any(
        other.span.file == block.span.file
        and block.span.line_start <= other.span.line_end
        and other.span.line_start <= block.span.line_end
        for other in chosen
    )
