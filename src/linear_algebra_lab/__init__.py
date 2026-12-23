"""Educational linear algebra algorithms implemented with Python lists."""

from .core import (
    add, column, dot, identity, matmul, matrix_shape, norm, scalar_multiply,
    subtract, transpose, vector_add, vector_subtract,
)
from .decompositions import lu_decomposition, qr_decomposition
from .eigen import power_iteration
from .linear_systems import gaussian_elimination, solve
from .metrics import determinant, inverse, rank

__all__ = [
    "matrix_shape", "identity", "transpose", "add", "subtract",
    "scalar_multiply", "matmul", "dot", "norm", "column",
    "vector_add", "vector_subtract", "gaussian_elimination", "solve",
    "lu_decomposition", "qr_decomposition", "power_iteration",
    "determinant", "inverse", "rank",
]
