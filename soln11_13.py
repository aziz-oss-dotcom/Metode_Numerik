"""
Numerical Methods for Engineers — Chapter 11
Problem 11.13: Gauss-Seidel With and Without Relaxation (λ=1.2)

Method   : Gauss-Seidel / SOR — overrelaxation factor λ=1.2
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def gauss_seidel_solve(A, b, tol=5.0, max_iter=200, lam=1.0):
    n = len(b)
    x = np.zeros(n)
    history = []

    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_gs = (b[i] - sigma) / A[i, i]
            x[i] = lam * x_gs + (1 - lam) * x_old[i]

        err = np.max(np.abs((x - x_old) / (x + 1e-15))) * 100
        history.append({'iter': it, 'x': x.copy(), 'err': err})
        if err < tol:
            return x, history, True

    return x, history, False


# === Parameters ===
# Row reordering applied to ensure diagonal dominance:
#   Row 3 → row 1: -8x1 + x2 - 2x3 = -20  (dominant in x1)
#   Row 1 → row 2:  2x1 - 6x2 - x3 = -38  (dominant in x2)
#   Row 2 → row 3: -3x1 - x2 + 7x3 = -34  (dominant in x3)

A = np.array([
    [-8,  1, -2],
    [ 2, -6, -1],
    [-3, -1,  7]
], dtype=float)
b = np.array([-20, -38, -34], dtype=float)

print("=" * 60)
print("Problem 11.13 — Gauss-Seidel ± Relaxation (λ=1.2, εs=5%)")
print("=" * 60)
print("\nSystem after row reordering:")
print(" -8x1 +  x2 - 2x3 = -20")
print("  2x1 - 6x2 -  x3 = -38")
print(" -3x1 -  x2 + 7x3 = -34")

# === Computation ===
# (a) without relaxation
print("\n(a) Without relaxation (λ=1.0):")
x_a, hist_a, conv_a = gauss_seidel_solve(A, b, tol=5.0, lam=1.0)
print(f"    Converged: {conv_a} | Iterations: {len(hist_a)}")
for i, xi in enumerate(x_a, 1):
    print(f"    x{i} = {xi:.4f}")

# (b) with overrelaxation λ=1.2
print("\n(b) With overrelaxation (λ=1.2):")
x_b, hist_b, conv_b = gauss_seidel_solve(A, b, tol=5.0, lam=1.2)
print(f"    Converged: {conv_b} | Iterations: {len(hist_b)}")
for i, xi in enumerate(x_b, 1):
    print(f"    x{i} = {xi:.4f}")

# === Results ===
x_exact = np.linalg.solve(A, b)
print("\nExact solution (numpy):")
for i, xi in enumerate(x_exact, 1):
    print(f"  x{i} = {xi:.4f}")
print("=" * 60)
