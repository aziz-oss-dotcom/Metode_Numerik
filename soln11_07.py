"""
Numerical Methods for Engineers — Chapter 11
Problem 11.7: Cholesky Factorization of a Diagonal Matrix

Method   : Cholesky factorization — analysis via Eq. (11.3) and (11.4)
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def cholesky_factorize(A):
    n = A.shape[0]
    L = np.zeros((n, n), dtype=float)
    for k in range(n):
        L[k, k] = np.sqrt(A[k, k] - np.sum(L[k, :k]**2))
        for i in range(k + 1, n):
            L[i, k] = (A[i, k] - np.sum(L[i, :k] * L[k, :k])) / L[k, k]
    return L


# === Parameters ===
A = np.array([
    [9,  0, 0],
    [0, 25, 0],
    [0,  0, 4]
], dtype=float)

# === Computation ===
L = cholesky_factorize(A)

print("=" * 60)
print("Problem 11.7 — Cholesky Factorization of a Diagonal Matrix")
print("=" * 60)
print("\nDiagonal matrix A:")
print(A)
print("\nResulting lower triangular matrix L:")
print(L)

# === Results ===
print("\nVerification: L @ L^T:")
print(L @ L.T)

print("""
Analysis (Eq. 11.3 & 11.4):
  Since A is diagonal, all off-diagonal entries A[i,k] = 0.
  Eq. 11.3 → L[i,k] = 0 for i != k  (no off-diagonal fill)
  Eq. 11.4 → L[k,k] = sqrt(A[k,k])

  Resulting factors:
    L[1,1] = sqrt(9)  = 3
    L[2,2] = sqrt(25) = 5
    L[3,3] = sqrt(4)  = 2

  → L is itself a diagonal matrix whose entries equal the
    square roots of the corresponding diagonal entries of A.
  → This result is consistent: the Cholesky factor of a
    diagonal matrix is the element-wise square root diagonal.
""")
print("=" * 60)
