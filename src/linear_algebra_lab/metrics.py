"""Determinant, inverse, and numerical rank."""

from .core import identity, matrix_shape
from .linear_systems import gaussian_elimination


def determinant(matrix, *, tol=1e-12):
    """Compute determinant by elimination with partial pivoting."""
    n, m = matrix_shape(matrix)
    if n != m:
        raise ValueError("Determinant requires a square matrix.")
    a = [list(map(float, row)) for row in matrix]
    sign = 1.0
    result = 1.0

    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k]))
        if abs(a[pivot][k]) <= tol:
            return 0.0
        if pivot != k:
            a[k], a[pivot] = a[pivot], a[k]
            sign *= -1.0
        value = a[k][k]
        result *= value
        for i in range(k + 1, n):
            factor = a[i][k] / value
            for j in range(k + 1, n):
                a[i][j] -= factor * a[k][j]
            a[i][k] = 0.0
    return sign * result


def inverse(matrix, *, tol=1e-12):
    """Compute A^-1 by solving A*x=e_j for each standard basis vector."""
    n, m = matrix_shape(matrix)
    if n != m:
        raise ValueError("Inverse requires a square matrix.")
    result = [[0.0] * n for _ in range(n)]
    for j in range(n):
        rhs = [1.0 if i == j else 0.0 for i in range(n)]
        solution = gaussian_elimination(matrix, rhs, tol=tol)
        for i in range(n):
            result[i][j] = solution[i]
    return result


def rank(matrix, *, tol=1e-10):
    """Estimate matrix rank using row reduction and a magnitude tolerance."""
    rows, cols = matrix_shape(matrix)
    a = [list(map(float, row)) for row in matrix]
    pivot_row = 0
    for col in range(cols):
        if pivot_row >= rows:
            break
        best = max(range(pivot_row, rows), key=lambda r: abs(a[r][col]))
        if abs(a[best][col]) <= tol:
            continue
        a[pivot_row], a[best] = a[best], a[pivot_row]
        pivot = a[pivot_row][col]
        for r in range(pivot_row + 1, rows):
            factor = a[r][col] / pivot
            for c in range(col, cols):
                a[r][c] -= factor * a[pivot_row][c]
        pivot_row += 1
    return pivot_row
