import pytest
from pricing import apply_discount


def test_negative_percent_is_rejected():
    with pytest.raises(ValueError):
        apply_discount(100.0, -5)
