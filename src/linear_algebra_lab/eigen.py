"""Iterative eigenvalue approximation."""

from .core import matrix_shape, norm


def power_iteration(matrix, *, max_iter=1000, tol=1e-10, initial=None):
    """Approximate a dominant eigenpair for a real square matrix.

    Returns (eigenvalue, normalized_eigenvector, iterations).
    Convergence is not guaranteed for every matrix or starting vector.
    """
    rows, cols = matrix_shape(matrix)
    if rows != cols:
        raise ValueError("Power iteration requires a square matrix.")
    if max_iter <= 0 or tol <= 0:
        raise ValueError("max_iter and tol must be positive.")

    n = rows
    vector = ([1.0] * n if initial is None else list(map(float, initial)))
    if len(vector) != n:
        raise ValueError("Initial vector length must match matrix dimension.")
    length = norm(vector)
    if length == 0:
        raise ValueError("Initial vector must be non-zero.")
    vector = [x / length for x in vector]

    eigenvalue = 0.0
    for iteration in range(1, max_iter + 1):
        product = [sum(matrix[i][j] * vector[j] for j in range(n))
                   for i in range(n)]
        product_norm = norm(product)
        if product_norm == 0:
            raise ValueError("Power iteration reached the zero vector.")
        next_vector = [x / product_norm for x in product]
        next_value = sum(
            next_vector[i] * sum(matrix[i][j] * next_vector[j] for j in range(n))
            for i in range(n)
        )

        difference = min(
            norm([next_vector[i] - vector[i] for i in range(n)]),
            norm([next_vector[i] + vector[i] for i in range(n)])
        )
        vector = next_vector
        eigenvalue = next_value
        if difference <= tol:
            return eigenvalue, vector, iteration

    return eigenvalue, vector, max_iter
