"""
Numerical Methods for Engineers — Chapter 11
Problem 11.9: Gauss-Seidel Iteration — Chemical Reactor System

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
    [ 15, -3,  -1],
    [ -3, 18,  -6],
    [ -4, -1,  12]
], dtype=float)
b = np.array([3300, 1200, 2400], dtype=float)

print("=" * 60)
print("Problem 11.9 — Gauss-Seidel: Chemical Reactor System")
print("=" * 60)

# check diagonal dominance
diag_dom = all(abs(A[i, i]) >= sum(abs(A[i, j]) for j in range(3) if j != i)
               for i in range(3))
print(f"\nDiagonally dominant? {diag_dom} → Gauss-Seidel is guaranteed to converge")

# === Computation ===
print("\nGauss-Seidel iterations (εs = 5%):")
x, history = gauss_seidel_solve(A, b, tol=5.0)

print(f"\n{'Iter':>4}  {'c1':>12}  {'c2':>12}  {'c3':>12}  {'Error%':>10}")
print("-" * 57)
for h in history:
    print(f"{h['iter']:>4}  {h['x'][0]:>12.4f}  {h['x'][1]:>12.4f}  {h['x'][2]:>12.4f}  {h['err']:>10.4f}")

# === Results ===
print("\nFinal Solution (concentrations in g/m³):")
for name, val in zip(['c1', 'c2', 'c3'], x):
    print(f"  {name} = {val:.4f} g/m³")

x_exact = np.linalg.solve(A, b)
print("\nExact solution (numpy):")
for name, val in zip(['c1', 'c2', 'c3'], x_exact):
    print(f"  {name} = {val:.4f} g/m³")
print("=" * 60)
