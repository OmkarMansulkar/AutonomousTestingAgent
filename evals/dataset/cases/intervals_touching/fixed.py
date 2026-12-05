"""Working with closed integer intervals, written as (start, end) pairs."""


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping intervals and return them sorted by start.

    Intervals are closed, so two that only touch, such as (1, 3) and (3, 5), share a
    point and are merged into (1, 5). The input may be in any order and is not
    modified. An empty list gives an empty list.
    """
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
