"""
Numerical Methods for Engineers — Chapter 11
Problem 11.11: Gauss-Seidel Iteration

Method   : Gauss-Seidel iterative method
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def gauss_seidel_solve(A, b, tol=5.0, max_iter=100):
    n = len(b)
    x = np.zeros(n)
    history = []

    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - sigma) / A[i, i]

        err = np.max(np.abs((x - x_old) / (x + 1e-15))) * 100
        history.append({'iter': it, 'x': x.copy(), 'err': err})

        if err < tol:
            print(f"  Converged at iteration {it}, error = {err:.4f}%")
            break

    return x, history


# === Parameters ===
A = np.array([
    [10,  2, -1],
    [-3, -6,  2],
    [ 1,  1,  5]
], dtype=float)
b = np.array([27, -61.5, -21.5])

print("=" * 60)
print("Problem 11.11 — Gauss-Seidel Iteration (εs = 5%)")
print("=" * 60)

# check diagonal dominance
diag_dom = all(abs(A[i, i]) >= sum(abs(A[i, j]) for j in range(3) if j != i)
               for i in range(3))
print(f"\nDiagonally dominant? {diag_dom}")

# === Computation ===
print("\nIterations:")
x, history = gauss_seidel_solve(A, b, tol=5.0)

print(f"\n{'Iter':>4}  {'x1':>12}  {'x2':>12}  {'x3':>12}  {'Error%':>10}")
print("-" * 57)
for h in history:
    print(f"{h['iter']:>4}  {h['x'][0]:>12.4f}  {h['x'][1]:>12.4f}  {h['x'][2]:>12.4f}  {h['err']:>10.4f}")

# === Results ===
print("\nFinal Solution:")
for i, xi in enumerate(x, 1):
    print(f"  x{i} = {xi:.4f}")

x_exact = np.linalg.solve(A, b)
print("\nExact solution (numpy):")
for i, xi in enumerate(x_exact, 1):
    print(f"  x{i} = {xi:.4f}")
print("=" * 60)
