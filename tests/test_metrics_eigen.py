import pytest
from linear_algebra_lab import determinant, inverse, matmul, power_iteration, rank


def test_determinant():
    assert determinant([[1, 2], [3, 4]]) == pytest.approx(-2)


def test_inverse():
    a = [[4, 7], [2, 6]]
    product = matmul(a, inverse(a))
    assert [value for row in product for value in row] == pytest.approx([1, 0, 0, 1])


def test_rank():
    assert rank([[1, 2, 3], [2, 4, 6], [1, 1, 1]]) == 2


def test_power_iteration_diagonal_matrix():
    value, vector, iterations = power_iteration([[2, 0], [0, 5]])
    assert value == pytest.approx(5, rel=1e-7)
    assert abs(vector[1]) == pytest.approx(1, rel=1e-7)
    assert iterations > 0
