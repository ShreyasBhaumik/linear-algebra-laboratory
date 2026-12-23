import pytest
from linear_algebra_lab import lu_decomposition, matmul, qr_decomposition, transpose


def close_matrix(a, b, tol=1e-9):
    return all(abs(a[i][j] - b[i][j]) < tol
               for i in range(len(a)) for j in range(len(a[0])))


def test_lu_decomposition_reconstructs_permuted_matrix():
    a = [[0, 2], [1, 1]]
    p, l, u = lu_decomposition(a)
    assert close_matrix(matmul(p, a), matmul(l, u))


def test_qr_decomposition_is_orthonormal_and_reconstructs():
    a = [[1, 1], [1, 0], [0, 1]]
    q, r = qr_decomposition(a)
    assert close_matrix(matmul(transpose(q), q), [[1, 0], [0, 1]])
    assert close_matrix(matmul(q, r), a)
