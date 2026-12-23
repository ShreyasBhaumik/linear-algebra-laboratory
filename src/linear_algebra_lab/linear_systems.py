"""Algorithms for solving linear systems."""

from .core import matrix_shape


def gaussian_elimination(matrix, rhs, *, tol=1e-12):
    """Solve Ax=b using Gaussian elimination with partial pivoting.

    Returns the solution vector. Raises ValueError for singular or
    dimensionally incompatible systems.
    """
    rows, cols = matrix_shape(matrix)
    if rows != cols:
        raise ValueError("A must be square.")
    if len(rhs) != rows:
        raise ValueError("Right-hand side length must match matrix rows.")
    if tol <= 0:
        raise ValueError("tol must be positive.")

    augmented = [list(map(float, matrix[i])) + [float(rhs[i])] for i in range(rows)]

    for pivot_col in range(rows):
        pivot_row = max(range(pivot_col, rows),
                        key=lambda r: abs(augmented[r][pivot_col]))
        if abs(augmented[pivot_row][pivot_col]) <= tol:
            raise ValueError("Matrix is singular to the requested tolerance.")
        augmented[pivot_col], augmented[pivot_row] = (
            augmented[pivot_row], augmented[pivot_col]
        )

        pivot = augmented[pivot_col][pivot_col]
        for row in range(pivot_col + 1, rows):
            factor = augmented[row][pivot_col] / pivot
            augmented[row][pivot_col] = 0.0
            for col in range(pivot_col + 1, rows + 1):
                augmented[row][col] -= factor * augmented[pivot_col][col]

    solution = [0.0] * rows
    for row in range(rows - 1, -1, -1):
        remainder = augmented[row][rows] - sum(
            augmented[row][col] * solution[col] for col in range(row + 1, rows)
        )
        solution[row] = remainder / augmented[row][row]
    return solution


def solve(matrix, rhs, *, tol=1e-12):
    """Public alias for Gaussian elimination with partial pivoting."""
    return gaussian_elimination(matrix, rhs, tol=tol)
