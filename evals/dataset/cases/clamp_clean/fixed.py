"""Numeric helpers."""


def clamp(value: float, low: float, high: float) -> float:
    """Limit ``value`` to the range from ``low`` to ``high``, both inclusive.

    Returns ``low`` when ``value`` is below it, ``high`` when it is above, and
    ``value`` itself otherwise. Raises ValueError if ``low`` is greater than ``high``.
    """
    if low > high:
        raise ValueError("low must not be greater than high")
    return max(low, min(value, high))
