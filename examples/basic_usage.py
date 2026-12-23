"""Examples for the Linear Algebra Laboratory."""

from linear_algebra_lab import (
    determinant, gaussian_elimination, inverse, lu_decomposition,
    matmul, power_iteration, qr_decomposition, rank, transpose,
)

A = [[4, 3], [6, 3]]
b = [10, 12]

print("A =", A)
print("A^T =", transpose(A))
print("det(A) =", determinant(A))
print("rank(A) =", rank(A))
print("Solution of Ax=b:", gaussian_elimination(A, b))
print("A inverse =", inverse(A))

P, L, U = lu_decomposition(A)
print("LU check P*A =", matmul(P, A))
print("LU check L*U =", matmul(L, U))

Q, R = qr_decomposition([[1, 1], [1, 0], [0, 1]])
print("QR reconstruction =", matmul(Q, R))

eigenvalue, eigenvector, iterations = power_iteration([[2, 0], [0, 5]])
print("Dominant eigenvalue:", eigenvalue)
print("Eigenvector:", eigenvector)
print("Iterations:", iterations)
