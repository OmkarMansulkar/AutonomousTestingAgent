"""Small statistics helpers."""


def median(values: list[float]) -> float:
    """Return the median of ``values``.

    For an odd number of values this is the middle value after sorting. For an even
    number it is the mean of the two middle values. The input list is not modified.
    Raises ValueError if ``values`` is empty.
    """
    if not values:
        raise ValueError("median of an empty list")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2
