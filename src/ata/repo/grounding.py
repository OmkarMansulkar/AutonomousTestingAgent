"""Check that evidence a model cites really exists.

A model proposes evidence as a quote with a file and line range. Before that evidence
may support anything, code looks the quote up. A quote that is found is marked grounded
and its line numbers are corrected to where it actually sits. A quote that is not found
stays ungrounded and counts for nothing, which is how invented or altered evidence is
kept out of a bug report.

Phase 1 checks that the quote exists in the cited file. Phase 3 adds a check that it is
the kind of text it claims to be (a docstring, a type hint, a test).
"""

import re
from collections.abc import Iterable

from ata.repo.index import RepoAccessError, RepoIndex
from ata.schemas import Evidence

MIN_QUOTE_CHARS = 6
MAX_QUOTE_CHARS = 400
# Source is shown to models with a "  12 | " prefix on each line. A model that copies a
# line may copy the prefix too, so it is removed before the quote is looked up.
_LINE_NUMBER = re.compile(r"^\s*\d+\s\|\s?", re.MULTILINE)


def ground_evidence(
    index: RepoIndex,
    items: Iterable[Evidence],
    *,
    user_context: str | None = None,
    probe_outputs: Iterable[str] = (),
) -> tuple[Evidence, ...]:
    normalised_probes = tuple(_normalise(text) for text in probe_outputs if text)
    return tuple(_ground(index, item, user_context, normalised_probes) for item in items)


def _ground(
    index: RepoIndex,
    item: Evidence,
    user_context: str | None,
    normalised_probes: tuple[str, ...],
) -> Evidence:
    quote = _normalise(_LINE_NUMBER.sub("", item.quote))[:MAX_QUOTE_CHARS]
    ungrounded = item.model_copy(update={"grounded": False, "quote": quote})
    # A name is allowed to be short; any other quote must be long enough to mean something.
    if len(quote) < (2 if item.kind == "name_only" else MIN_QUOTE_CHARS):
        return ungrounded

    if item.kind == "user_context":
        found = user_context is not None and quote in _normalise(user_context)
        return ungrounded.model_copy(update={"grounded": found, "file": None})
    if item.kind == "probe":
        # A probe is grounded only against outputs of probes actually run by the investigator.
        found = any(quote in probe_text for probe_text in normalised_probes)
        return ungrounded.model_copy(
            update={"grounded": found, "file": None, "line_start": None, "line_end": None}
        )
    if item.file is None:
        return ungrounded

    try:
        lines = index.read_file(item.file).text.splitlines()
    except (RepoAccessError, OSError):
        return ungrounded
    located = _locate(lines, quote, near=item.line_start or 1)
    if located is None:
        return ungrounded
    return ungrounded.model_copy(
        update={"grounded": True, "line_start": located[0], "line_end": located[1]}
    )


def _locate(lines: list[str], quote: str, *, near: int) -> tuple[int, int] | None:
    """Find a whitespace-normalised quote; return its first and last line (1-based).

    The quote may span lines and may be indented differently than the file, so both are
    compared with runs of whitespace collapsed. When the quote occurs more than once,
    the occurrence closest to the cited line wins.
    """
    pieces: list[str] = []
    piece_lines: list[int] = []
    for number, line in enumerate(lines, start=1):
        normalised = _normalise(line)
        if normalised:
            pieces.append(normalised)
            piece_lines.append(number)
    haystack = " ".join(pieces)

    # Where each piece starts in the haystack, to map a match back to line numbers.
    starts: list[int] = []
    position = 0
    for piece in pieces:
        starts.append(position)
        position += len(piece) + 1

    def line_at(offset: int) -> int:
        index = max(i for i, start in enumerate(starts) if start <= offset)
        return piece_lines[index]

    best: tuple[int, int] | None = None
    offset = haystack.find(quote)
    while offset != -1:
        candidate = (line_at(offset), line_at(offset + len(quote) - 1))
        if best is None or abs(candidate[0] - near) < abs(best[0] - near):
            best = candidate
        offset = haystack.find(quote, offset + 1)
    return best


def _normalise(text: str) -> str:
    return " ".join(text.split())
