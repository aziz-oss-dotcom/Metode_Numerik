"""
Numerical Methods for Engineers — Chapter 11
Problem 11.15: Convergence Analysis of Gauss-Seidel (Three Equation Sets)

Method   : Gauss-Seidel — diagonal dominance and convergence testing
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def gauss_seidel_solve(A, b, tol=1e-6, max_iter=50):
    n = len(b)
    x = np.zeros(n)
    errors = []

    for it in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            if abs(A[i, i]) < 1e-15:
                return x, errors, False
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - sigma) / A[i, i]

        err = np.max(np.abs(x - x_old))
        errors.append(err)
        if err < tol:
            return x, errors, True

    return x, errors, False


def check_diagonal_dominance(A, name):
    n = A.shape[0]
    dominant = True
    for i in range(n):
        off = sum(abs(A[i, j]) for j in range(n) if j != i)
        if abs(A[i, i]) < off:
            dominant = False
    print(f"  {name}: diagonally dominant = {dominant}")
    return dominant


print("=" * 60)
print("Problem 11.15 — Convergence Analysis: Gauss-Seidel (3 Sets)")
print("=" * 60)

# === Parameters ===
# Set 1
A1 = np.array([
    [ 9, 3,  1],
    [-6, 0,  8],
    [ 2, 5, -1]
], dtype=float)
b1 = np.array([13, 2, 6], dtype=float)

# Set 2
A2 = np.array([
    [1, 1,  6],
    [1, 5, -1],
    [4, 2, -2]
], dtype=float)
b2 = np.array([8, 5, 4], dtype=float)

# Set 3
A3 = np.array([
    [-3, 4,  5],
    [-2, 2, -4],
    [ 0, 2, -1]
], dtype=float)
b3 = np.array([6, -3, 1], dtype=float)

datasets = [("Set 1", A1, b1), ("Set 2", A2, b2), ("Set 3", A3, b3)]

# === Computation ===
print("\nDiagonal Dominance Check:")
for name, A, b in datasets:
    check_diagonal_dominance(A, name)

print("\nGauss-Seidel Results (50 iterations):")
for name, A, b in datasets:
    x, errors, converged = gauss_seidel_solve(A, b)
    x_exact = np.linalg.solve(A, b)
    print(f"\n  {name}:")
    print(f"    Converged       : {converged}")
    print(f"    GS solution     : {np.round(x, 4)}")
    print(f"    Exact solution  : {np.round(x_exact, 4)}")
    if not converged and len(errors) > 2:
        trend = "divergent" if errors[-1] > errors[-2] else "oscillating"
        print(f"    Error trend     : {trend} (final error = {errors[-1]:.4f})")

# === Results ===
print("""
Conclusions:
  - The equation sets that fail to converge are those lacking diagonal dominance.
  - Diagonal dominance condition: |A[i,i]| >= sum(|A[i,j]|) for all i (j≠i)
  - Gauss-Seidel convergence is guaranteed when diagonal dominance holds.
""")
print("=" * 60)
