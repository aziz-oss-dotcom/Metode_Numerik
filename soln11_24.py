"""
Numerical Methods for Engineers — Chapter 11
Problem 11.24: Thomas Algorithm Program (User-Friendly Implementation)

Method   : Thomas Algorithm — verified against Example 11.1
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def thomas_elimination(lower, main, upper, rhs, verbose=False):
    """
    Solve a tridiagonal linear system using the Thomas Algorithm.

    Parameters:
        lower  : subdiagonal array (n-1 elements)
        main   : main diagonal array (n elements)
        upper  : superdiagonal array (n-1 elements)
        rhs    : right-hand side vector (n elements)
        verbose: display intermediate computational steps

    Returns:
        x : solution array
    """
    n = len(rhs)
    # preserve original input values
    e = list(lower)
    f = list(main)
    g = list(upper)
    r = list(rhs)

    if verbose:
        print("\n--- Forward Elimination ---")

    # forward elimination pass
    for i in range(1, n):
        factor = e[i - 1] / f[i - 1]
        f[i] = f[i] - factor * g[i - 1]
        r[i] = r[i] - factor * r[i - 1]
        if verbose:
            print(f"  Step {i}: factor={factor:.4f}, f[{i}]={f[i]:.4f}, r[{i}]={r[i]:.4f}")

    # backward substitution pass
    if verbose:
        print("\n--- Backward Substitution ---")
    x = [0.0] * n
    x[-1] = r[-1] / f[-1]
    if verbose:
        print(f"  x[{n}] = {x[-1]:.4f}")
    for i in range(n - 2, -1, -1):
        x[i] = (r[i] - g[i] * x[i + 1]) / f[i]
        if verbose:
            print(f"  x[{i+1}] = {x[i]:.4f}")

    return np.array(x)


# === Parameters ===
# Test case: Example 11.1 from the reference text
print("=" * 60)
print("Problem 11.24 — Thomas Algorithm (User-Friendly)")
print("=" * 60)
print("\nTest case: Example 11.1")

n = 4
main  = [2.04, 2.04, 2.04, 2.04]
lower = [-1.0, -1.0, -1.0]
upper = [-1.0, -1.0, -1.0]
rhs   = [40.8, 0.8, 0.8, 200.8]

# === Computation ===
x = thomas_elimination(lower, main, upper, rhs, verbose=True)

# === Results ===
print("\nFinal Solution (Thomas Algorithm):")
for i, xi in enumerate(x, 1):
    print(f"  T{i} = {xi:.4f}")

# construct full matrix for verification
A = (np.diag(main)
    + np.diag(lower, -1)
    + np.diag(upper, 1))
x_np = np.linalg.solve(A, np.array(rhs))
print("\nVerification:")
for i, xi in enumerate(x_np, 1):
    print(f"  T{i} = {xi:.4f}")

print(f"\nMax discrepancy: {np.max(np.abs(x - x_np)):.2e}")
print("=" * 60)
