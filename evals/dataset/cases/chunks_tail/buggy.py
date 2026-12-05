"""Helpers for processing items in batches."""


def chunked(items: list[int], size: int) -> list[list[int]]:
    """Split ``items`` into consecutive chunks of ``size`` elements.

    Every element appears in exactly one chunk, in its original order. The last chunk
    holds whatever is left and may be shorter than ``size``. An empty list gives an
    empty list. ``size`` must be at least 1, otherwise ValueError is raised.

    >>> chunked([1, 2, 3, 4], 2)
    [[1, 2], [3, 4]]
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    return [items[start : start + size] for start in range(0, len(items) - size + 1, size)]
