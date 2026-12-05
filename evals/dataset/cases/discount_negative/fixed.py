"""Price calculations for the checkout."""


def apply_discount(price: float, percent: float) -> float:
    """Return ``price`` reduced by ``percent`` percent.

    ``percent`` must be between 0 and 100 inclusive. Any other value raises ValueError.

    >>> apply_discount(200.0, 25)
    150.0
    """
    if not 0 <= percent <= 100:
        raise ValueError(f"percent must be between 0 and 100, got {percent}")
    return price * (100 - percent) / 100
