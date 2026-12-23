import pytest
from linear_algebra_lab import gaussian_elimination


def test_gaussian_elimination_with_pivoting():
    solution = gaussian_elimination([[0, 2], [1, 1]], [4, 3])
    assert solution == pytest.approx([1, 2])


def test_singular_system_raises():
    with pytest.raises(ValueError):
        gaussian_elimination([[1, 2], [2, 4]], [3, 6])
