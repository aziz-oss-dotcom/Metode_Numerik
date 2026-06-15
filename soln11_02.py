"""
Numerical Methods for Engineers — Chapter 11
Problem 11.2: Matrix Inverse via LU Decomposition

Method   : LU decomposition with unit vectors
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np
from scipy.linalg import lu, solve_triangular


def matrix_inverse_compute(A):
    """
    Compute the matrix inverse using LU decomposition and unit vectors.

    For each unit vector e_i, solve A * x_i = e_i.
    The columns x_i collectively form A^-1.
    """
    n = A.shape[0]
    P, L, U = lu(A)
    A_inv = np.zeros((n, n))

    for i in range(n):
        # construct unit vector e_i
        e = np.zeros(n)
        e[i] = 1.0

        # solve L*y = P*e (forward substitution)
        y = solve_triangular(L, P @ e, lower=True)

        # solve U*x = y (backward substitution pass)
        x = solve_triangular(U, y, lower=False)

        A_inv[:, i] = x

    return A_inv


# === Parameters ===
A = np.array([
    [ 0.8, -0.4,  0.0],
    [-0.4,  0.8, -0.4],
    [ 0.0, -0.4,  0.8]
])

# === Computation ===
A_inv = matrix_inverse_compute(A)

print("=" * 60)
print("Problem 11.2 — Matrix Inverse via LU Decomposition")
print("=" * 60)
print("\nCoefficient matrix A:")
print(A)
print("\nInverse of A (via LU + unit vectors):")
print(np.round(A_inv, 6))

# Verification: A * A^-1 should equal I
I_check = A @ A_inv
print("\nVerification: A @ A_inv (expected = I):")
print(np.round(I_check, 6))

# === Results ===
A_inv_np = np.linalg.inv(A)
print("\nExact solution (numpy):")
print(np.round(A_inv_np, 6))
print(f"\nMax discrepancy: {np.max(np.abs(A_inv - A_inv_np)):.2e}")
print("=" * 60)
