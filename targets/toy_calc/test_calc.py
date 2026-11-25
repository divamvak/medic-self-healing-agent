import pytest

from calc import moving_average


def test_basic_window():
    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]


def test_window_equals_length():
    assert moving_average([2, 4, 6], 3) == [4.0]


def test_window_larger_than_input():
    assert moving_average([1, 2], 5) == []


def test_invalid_window():
    with pytest.raises(ValueError):
        moving_average([1, 2, 3], 0)
