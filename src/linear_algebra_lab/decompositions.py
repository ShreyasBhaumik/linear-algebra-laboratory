"""LU and QR matrix decompositions."""

import math
from .core import matrix_shape, norm, dot


def lu_decomposition(matrix, *, tol=1e-12):
    """Return (P, L, U) such that P*A = L*U using partial pivoting."""
    n, m = matrix_shape(matrix)
    if n != m:
        raise ValueError("LU decomposition requires a square matrix.")
    if tol <= 0:
        raise ValueError("tol must be positive.")

    u = [list(map(float, row)) for row in matrix]
    l = [[0.0] * n for _ in range(n)]
    p = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(u[i][k]))
        if abs(u[pivot][k]) <= tol:
            raise ValueError("Matrix is singular to the requested tolerance.")
        if pivot != k:
            u[k], u[pivot] = u[pivot], u[k]
            p[k], p[pivot] = p[pivot], p[k]
            # Swap only the already-computed portion of L.
            for j in range(k):
                l[k][j], l[pivot][j] = l[pivot][j], l[k][j]

        l[k][k] = 1.0
        for i in range(k + 1, n):
            factor = u[i][k] / u[k][k]
            l[i][k] = factor
            for j in range(k, n):
                u[i][j] -= factor * u[k][j]

    return p, l, u


def qr_decomposition(matrix, *, tol=1e-12):
    """Return thin Q and R using modified Gram-Schmidt.

    Q has shape m-by-n and R has shape n-by-n for an m-by-n input.
    Columns must be linearly independent.
    """
    rows, cols = matrix_shape(matrix)
    if rows < cols:
        raise ValueError("QR requires rows >= columns for this thin form.")
    if tol <= 0:
        raise ValueError("tol must be positive.")

    q_columns = []
    r = [[0.0] * cols for _ in range(cols)]

    for j in range(cols):
        v = [float(matrix[i][j]) for i in range(rows)]
        for i, q in enumerate(q_columns):
            coefficient = dot(q, v)
            r[i][j] = coefficient
            v = [v[k] - coefficient * q[k] for k in range(rows)]

        length = norm(v)
        if length <= tol:
            raise ValueError("Matrix columns are linearly dependent.")
        r[j][j] = length
        q_columns.append([value / length for value in v])

    q = [[q_columns[j][i] for j in range(cols)] for i in range(rows)]
    return q, r
