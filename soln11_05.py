"""
Numerical Methods for Engineers — Chapter 11
Problem 11.5: Cholesky Factorization and System Solve

Method   : Cholesky factorization with forward/backward substitution
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np
from scipy.linalg import solve_triangular


def cholesky_factorize(A):
    """Cholesky factorization: A = L @ L.T"""
    n = A.shape[0]
    L = np.zeros_like(A, dtype=float)
    for k in range(n):
        L[k, k] = np.sqrt(A[k, k] - np.sum(L[k, :k]**2))
        for i in range(k + 1, n):
            L[i, k] = (A[i, k] - np.sum(L[i, :k] * L[k, :k])) / L[k, k]
    return L


def gauss_seidel_solve(L, b):
    """
    Solve A*x = b given A = L @ L.T via two-stage substitution.
    Stage 1: L*y = b  (forward substitution)
    Stage 2: L.T*x = y (backward substitution pass)
    """
    y = solve_triangular(L, b, lower=True)
    x = solve_triangular(L.T, y, lower=False)
    return x


# === Parameters ===
A = np.array([
    [  6,  15,   55],
    [ 15,  55,  225],
    [ 55, 225,  979]
], dtype=float)

b = np.array([152.6, 585.6, 2488.8])

# === Computation ===
L = cholesky_factorize(A)

print("=" * 60)
print("Problem 11.5 — Cholesky Factorization + Solve")
print("=" * 60)
print("\nLower triangular matrix L:")
print(np.round(L, 6))

# === Results ===
x = gauss_seidel_solve(L, b)
print("\nFinal Solution:")
for name, val in zip(['a0', 'a1', 'a2'], x):
    print(f"  {name} = {val:.6f}")

print("\nVerification: A @ x:")
print(f"  Computed : {A @ x}")
print(f"  Expected : {b}")
print(f"\nMax discrepancy: {np.max(np.abs(A @ x - b)):.2e}")
print("=" * 60)
