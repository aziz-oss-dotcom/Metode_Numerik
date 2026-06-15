"""
Numerical Methods for Engineers — Chapter 11
Problem 11.4: Verification of Cholesky Decomposition (Example 11.2)

Method   : Cholesky factorization — verification via [A] = [L][L]^T
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def cholesky_factorize(A):
    """
    Cholesky factorization: A = L @ L.T
    Applies Equations (11.3) and (11.4) from the reference text.
    """
    n = A.shape[0]
    L = np.zeros_like(A, dtype=float)

    for k in range(n):
        # compute diagonal element (Eq. 11.4)
        L[k, k] = np.sqrt(A[k, k] - sum(L[k, j]**2 for j in range(k)))

        # compute off-diagonal elements (Eq. 11.3)
        for i in range(k + 1, n):
            L[i, k] = (A[i, k] - sum(L[i, j] * L[k, j] for j in range(k))) / L[k, k]

    return L


# === Parameters ===
# Matrix from Example 11.2
A = np.array([
    [  6,  15,   55],
    [ 15,  55,  225],
    [ 55, 225,  979]
], dtype=float)

# === Computation ===
L = cholesky_factorize(A)

print("=" * 60)
print("Problem 11.4 — Verification of Cholesky Decomposition")
print("=" * 60)
print("\nLower triangular matrix L:")
print(np.round(L, 6))

print("\nTranspose L^T:")
print(np.round(L.T, 6))

# Verification: L @ L^T must equal A
A_reconstructed = L @ L.T
print("\nProduct L @ L^T (expected = A):")
print(np.round(A_reconstructed, 6))

# === Results ===
print("\nOriginal matrix A:")
print(A)

print(f"\nMax discrepancy |A - L@L^T|: {np.max(np.abs(A - A_reconstructed)):.2e}")
print("\nConclusion: Cholesky decomposition VALID ✓" if np.allclose(A, A_reconstructed) else "ERROR!")
print("=" * 60)
