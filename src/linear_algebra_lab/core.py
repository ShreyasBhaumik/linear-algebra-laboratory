"""Basic matrix and vector operations."""

import math


def matrix_shape(matrix):
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise ValueError("Matrix must be a non-empty sequence of rows.")
    if not all(isinstance(row, (list, tuple)) and row for row in matrix):
        raise ValueError("Every matrix row must be a non-empty sequence.")
    columns = len(matrix[0])
    if any(len(row) != columns for row in matrix):
        raise ValueError("Matrix rows must all have the same length.")
    for row in matrix:
        for value in row:
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError("Matrix entries must be finite real numbers.")
    return len(matrix), columns


def _same_shape(a, b):
    if matrix_shape(a) != matrix_shape(b):
        raise ValueError("Matrices must have the same dimensions.")


def identity(size):
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("size must be a positive integer.")
    return [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]


def transpose(matrix):
    matrix_shape(matrix)
    return [list(row) for row in zip(*matrix)]


def add(a, b):
    _same_shape(a, b)
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def subtract(a, b):
    _same_shape(a, b)
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def scalar_multiply(scalar, matrix):
    matrix_shape(matrix)
    if not isinstance(scalar, (int, float)) or not math.isfinite(float(scalar)):
        raise ValueError("Scalar must be a finite real number.")
    return [[scalar * value for value in row] for row in matrix]


def matmul(a, b):
    rows_a, cols_a = matrix_shape(a)
    rows_b, cols_b = matrix_shape(b)
    if cols_a != rows_b:
        raise ValueError("Inner matrix dimensions must agree.")
    return [
        [sum(a[i][k] * b[k][j] for k in range(cols_a)) for j in range(cols_b)]
        for i in range(rows_a)
    ]


def dot(u, v):
    if len(u) != len(v) or not u:
        raise ValueError("Vectors must be non-empty and have equal lengths.")
    return sum(x * y for x, y in zip(u, v))


def norm(vector):
    return math.sqrt(sum(value * value for value in vector))


def column(matrix, index):
    rows, cols = matrix_shape(matrix)
    if not 0 <= index < cols:
        raise IndexError("Column index out of range.")
    return [matrix[i][index] for i in range(rows)]


def vector_add(u, v):
    if len(u) != len(v):
        raise ValueError("Vectors must have equal lengths.")
    return [x + y for x, y in zip(u, v)]


def vector_subtract(u, v):
    if len(u) != len(v):
        raise ValueError("Vectors must have equal lengths.")
    return [x - y for x, y in zip(u, v)]
