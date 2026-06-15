"""
Numerical Methods for Engineers — Chapter 11
Problem 11.6: Cholesky Factorization — Step-by-Step

Method   : Cholesky factorization with detailed intermediate output
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np
from scipy.linalg import solve_triangular


def cholesky_factorize(A):
    """Cholesky factorization with detailed step-by-step output."""
    n = A.shape[0]
    L = np.zeros((n, n), dtype=float)

    print("\n--- Cholesky Factorization Steps ---")
    for k in range(n):
        # compute diagonal element
        inner = np.sum(L[k, :k]**2)
        L[k, k] = np.sqrt(A[k, k] - inner)
        print(f"L[{k+1},{k+1}] = sqrt({A[k,k]} - {inner:.4f}) = {L[k,k]:.6f}")

        # compute off-diagonal elements
        for i in range(k + 1, n):
            inner2 = np.sum(L[i, :k] * L[k, :k])
            L[i, k] = (A[i, k] - inner2) / L[k, k]
            print(f"L[{i+1},{k+1}] = ({A[i,k]} - {inner2:.4f}) / {L[k,k]:.4f} = {L[i,k]:.6f}")

    return L


# === Parameters ===
A = np.array([
    [ 8, 20, 15],
    [20, 80, 50],
    [15, 50, 60]
], dtype=float)

b = np.array([100, 250, 100], dtype=float)

print("=" * 60)
print("Problem 11.6 — Cholesky Factorization (Manual Steps)")
print("=" * 60)
print("\nCoefficient matrix A:")
print(A)

# === Computation ===
L = cholesky_factorize(A)

print("\nLower triangular matrix L:")
print(np.round(L, 6))

# === Results ===
y = solve_triangular(L, b, lower=True)
x = solve_triangular(L.T, y, lower=False)

print("\nFinal Solution:")
for i, xi in enumerate(x, 1):
    print(f"  x{i} = {xi:.6f}")

print(f"\nVerification: A @ x = b: {np.allclose(A @ x, b)}")
print("=" * 60)
