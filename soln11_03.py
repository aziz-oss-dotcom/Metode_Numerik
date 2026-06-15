"""
Numerical Methods for Engineers — Chapter 11
Problem 11.3: Thomas Algorithm for Crank-Nicolson System

Method   : Thomas Algorithm (tridiagonal matrix algorithm)
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def thomas_elimination(a, b, c, d):
    """Solve a tridiagonal system using the Thomas Algorithm."""
    n = len(d)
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
n = 4
diag  = [2.01475] * n
sub   = [-0.020875] * (n - 1)   # subdiagonal entries
sup   = [-0.020875] * (n - 1)   # superdiagonal entries
rhs   = [4.175, 0.0, 0.0, 2.0875]

# === Computation ===
T = thomas_elimination(sub, diag, sup, rhs)

print("=" * 60)
print("Problem 11.3 — Thomas Algorithm (Crank-Nicolson)")
print("=" * 60)
print("\nFinal Solution:")
for i, Ti in enumerate(T, 1):
    print(f"  T{i} = {Ti:.6f}")

# === Results ===
A = (np.diag([2.01475]*4)
   + np.diag([-0.020875]*3, 1)
   + np.diag([-0.020875]*3, -1))
b = np.array([4.175, 0.0, 0.0, 2.0875])
T_np = np.linalg.solve(A, b)
print("\nVerification:")
for i, Ti in enumerate(T_np, 1):
    print(f"  T{i} = {Ti:.6f}")
print(f"\nMax discrepancy: {np.max(np.abs(T - T_np)):.2e}")
print("=" * 60)
