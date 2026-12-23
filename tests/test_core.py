import pytest
from linear_algebra_lab import add, identity, matmul, transpose


def test_matrix_addition():
    assert add([[1, 2]], [[3, 4]]) == [[4, 6]]


def test_matrix_multiplication():
    assert matmul([[1, 2], [3, 4]], [[2], [1]]) == [[4], [10]]


def test_transpose():
    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]


def test_rejects_ragged_matrix():
    with pytest.raises(ValueError):
        transpose([[1, 2], [3]])
