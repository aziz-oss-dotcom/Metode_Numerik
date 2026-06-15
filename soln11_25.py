"""
Numerical Methods for Engineers — Chapter 11
Problem 11.25: Cholesky Factorization Program (User-Friendly Implementation)

Method   : Cholesky factorization — verified against Example 11.2
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np
from scipy.linalg import solve_triangular


def cholesky_factorize(A, verbose=False):
    """
    Cholesky factorization: A = L @ L^T
    Based on Figure 11.3 from the reference text.

    Parameters:
        A       : symmetric positive definite matrix
        verbose : display intermediate computational steps

    Returns:
        L : lower triangular factor
    """
    n = A.shape[0]
    L = np.zeros((n, n), dtype=float)

    if verbose:
        print("\n--- Cholesky Factorization Steps ---")

    for k in range(n):
        # compute diagonal element (Eq. 11.4)
        inner = sum(L[k, j]**2 for j in range(k))
        L[k, k] = np.sqrt(A[k, k] - inner)
        if verbose:
            print(f"  L[{k+1},{k+1}] = sqrt({A[k,k]:.4f} - {inner:.4f}) = {L[k,k]:.6f}")

        # compute off-diagonal elements (Eq. 11.3)
        for i in range(k + 1, n):
            inner2 = sum(L[i, j] * L[k, j] for j in range(k))
            L[i, k] = (A[i, k] - inner2) / L[k, k]
            if verbose:
                print(f"  L[{i+1},{k+1}] = ({A[i,k]:.4f} - {inner2:.4f}) / {L[k,k]:.4f} = {L[i,k]:.6f}")

    return L


def cholesky_system_solve(L, b):
    """Solve A x = b given the Cholesky factor L (where A = L @ L^T)."""
    y = solve_triangular(L, b, lower=True)
    x = solve_triangular(L.T, y, lower=False)
    return x


# === Parameters ===
# Test case: Example 11.2 from the reference text
print("=" * 60)
print("Problem 11.25 — Cholesky Factorization Program")
print("=" * 60)
print("\nTest case: Example 11.2")

A = np.array([
    [  6,  15,   55],
    [ 15,  55,  225],
    [ 55, 225,  979]
], dtype=float)
b = np.array([152.6, 585.6, 2488.8])

# === Computation ===
L = cholesky_factorize(A, verbose=True)

print(f"\nLower triangular matrix L:")
print(np.round(L, 6))
print(f"\nVerification: L @ L^T = A: {np.allclose(L @ L.T, A)}")

# === Results ===
x = cholesky_system_solve(L, b)
print(f"\nFinal Solution:")
for name, val in zip(['a0', 'a1', 'a2'], x):
    print(f"  {name} = {val:.6f}")

print(f"\nVerification: A @ x = b: {np.allclose(A @ x, b)}")
print("=" * 60)
