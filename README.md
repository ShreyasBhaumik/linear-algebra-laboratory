# Linear Algebra Laboratory

An educational Python library implementing foundational linear algebra operations and numerical algorithms from first principles.

The project is designed to make matrix algorithms transparent and inspectable. Core routines use Python lists and the standard library rather than delegating the algorithms to NumPy or SciPy.

## Features

- **Matrix operations:** addition, subtraction, scalar multiplication, multiplication, transpose, identity.
- **Linear systems:** Gaussian elimination with partial pivoting.
- **Matrix decompositions:** LU decomposition with partial pivoting and thin QR decomposition using modified Gram–Schmidt.
- **Matrix properties:** determinant, inverse, and numerical rank.
- **Eigenvalue approximation:** power iteration for a dominant eigenpair.
- **Tests and examples:** pytest test suite and runnable example script.

## Requirements

- Python 3.9+
- No runtime third-party dependencies
- pytest for development and tests

## Installation

```bash
git clone https://github.com/ShreyasBhaumik/linear-algebra-laboratory.git
cd linear-algebra-laboratory
python -m pip install -e ".[dev]"
```

## Quick start

```python
from linear_algebra_lab import (
    determinant, gaussian_elimination, inverse, matmul,
    lu_decomposition, qr_decomposition, power_iteration,
)

A = [[4, 3], [6, 3]]
b = [10, 12]

print("det(A):", determinant(A))
print("solution:", gaussian_elimination(A, b))
print("inverse:", inverse(A))

P, L, U = lu_decomposition(A)
print("P*A:", matmul(P, A))
print("L*U:", matmul(L, U))

Q, R = qr_decomposition([[1, 1], [1, 0], [0, 1]])
print("Q*R:", matmul(Q, R))

value, vector, iterations = power_iteration([[2, 0], [0, 5]])
print("dominant eigenvalue:", value)
```

## Mathematical overview

### Gaussian elimination with partial pivoting

For a linear system \(Ax=b\), the algorithm applies elementary row operations to reduce the augmented matrix to upper-triangular form, then uses back substitution. Partial pivoting selects the largest-magnitude available entry in the current pivot column to improve numerical stability.

### LU decomposition

The implementation returns permutation, lower-triangular, and upper-triangular matrices satisfying

\[
PA=LU.
\]

The permutation matrix accounts for row swaps.

### QR decomposition

Modified Gram–Schmidt constructs an orthonormal set of columns \(Q\) and an upper-triangular matrix \(R\), satisfying

\[
A=QR.
\]

This implementation returns the thin QR factorisation and requires linearly independent columns.

### Power iteration

For a suitable initial vector, repeated multiplication by \(A\) and normalisation can approximate a dominant eigenvector. The eigenvalue is estimated using the Rayleigh quotient. Convergence depends on the spectrum and starting vector; it is not guaranteed for every matrix.

## Project structure

```text
linear-algebra-laboratory/
├── src/
│   └── linear_algebra_lab/
│       ├── __init__.py
│       ├── core.py
│       ├── linear_systems.py
│       ├── decompositions.py
│       ├── metrics.py
│       └── eigen.py
├── tests/
├── examples/
├── .github/workflows/ci.yml
├── pyproject.toml
├── README.md
├── LICENSE
└── .gitignore
```

## Run examples

```bash
python examples/basic_usage.py
```

## Run tests

```bash
python -m pytest
```

## Limitations

- Real-valued matrices only; complex-valued matrix support is not yet implemented.
- Gaussian elimination requires a square, nonsingular coefficient matrix.
- LU decomposition currently handles square matrices.
- QR uses modified Gram–Schmidt, which can lose orthogonality for ill-conditioned inputs.
- Numerical rank depends on the selected tolerance.
- Power iteration estimates a dominant eigenpair only when its convergence assumptions are satisfied.
- Singular Value Decomposition, Cholesky decomposition, iterative solvers, and condition-number estimation are planned extensions.

This is an educational project, not a validated replacement for production numerical linear algebra libraries.

## Roadmap

- [x] Basic matrix and vector operations
- [x] Gaussian elimination with partial pivoting
- [x] LU decomposition
- [x] QR decomposition
- [x] Determinant, inverse, and rank
- [x] Power iteration
- [ ] Cholesky decomposition
- [ ] Singular Value Decomposition
- [ ] Jacobi eigenvalue algorithm
- [ ] Iterative solvers (Jacobi, Gauss–Seidel, conjugate gradient)
- [ ] Condition numbers and residual/error analysis
- [ ] Visualisation and benchmarking

## License

MIT License. See `LICENSE`.
