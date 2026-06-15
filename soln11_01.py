"""
Numerical Methods for Engineers — Chapter 11
Problem 11.1: Thomas Algorithm (Tridiagonal System)

Method   : Thomas Algorithm (tridiagonal matrix algorithm)
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def thomas_elimination(a, b, c, d):
    """
    Solve a tridiagonal linear system using the Thomas Algorithm.

    Parameters:
        a : list/array subdiagonal entries (length n-1)
        b : list/array main diagonal entries (length n)
        c : list/array superdiagonal entries (length n-1)
        d : list/array right-hand side vector (length n)

    Returns:
        x : solution array
    """
    n = len(d)
    # preserve original input values
    b = list(b)
    d = list(d)

    # forward elimination pass
    for i in range(1, n):
        factor = a[i - 1] / b[i - 1]
        b[i] -= factor * c[i - 1]
        d[i] -= factor * d[i - 1]

    # backward substitution pass
    x = [0.0] * n
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]

    return np.array(x)


# === Parameters ===
# subdiagonal, main diagonal, superdiagonal, right-hand side
a = [-0.4, -0.4]       # subdiagonal entries (n-1 elements)
b = [0.8, 0.8, 0.8]    # main diagonal entries
c = [-0.4, -0.4]       # superdiagonal entries (n-1 elements)
d = [41, 25, 105]      # right-hand side vector

# === Computation ===
x = thomas_elimination(a, b, c, d)
print("=" * 60)
print("Problem 11.1 — Thomas Algorithm")
print("=" * 60)
print("\n(a) Solution via Thomas Algorithm:")
for i, xi in enumerate(x, 1):
    print(f"  x{i} = {xi:.6f}")

# === Results ===
A = np.array([
    [ 0.8, -0.4,  0.0],
    [-0.4,  0.8, -0.4],
    [ 0.0, -0.4,  0.8]
])
b_vec = np.array([41, 25, 105], dtype=float)
x_np = np.linalg.solve(A, b_vec)

print("\n(b) Verification:")
for i, xi in enumerate(x_np, 1):
    print(f"  x{i} = {xi:.6f}")

print(f"\nMax discrepancy: {np.max(np.abs(x - x_np)):.2e}")
print("=" * 60)
