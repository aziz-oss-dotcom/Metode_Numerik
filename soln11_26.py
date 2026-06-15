"""
Numerical Methods for Engineers — Chapter 11
Problem 11.26: Gauss-Seidel Solver Program (User-Friendly Implementation)

Method   : Gauss-Seidel / SOR — verified against Example 11.3
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def gauss_seidel_solve(A, b, x0=None, tol=1.0, max_iter=100,
                        lam=1.0, verbose=True):
    """
    Gauss-Seidel Successive Over-Relaxation (SOR) solver.
    Based on Figure 11.6 from the reference text.

    Parameters:
        A       : coefficient matrix (n × n)
        b       : right-hand side vector (n)
        x0      : initial guess vector (default: zero vector)
        tol     : relative error tolerance (%)
        max_iter: maximum iteration count
        lam     : relaxation factor (lam=1.0 → standard Gauss-Seidel)
        verbose : print iteration table

    Returns:
        x       : final solution vector
        n_iter  : number of iterations performed
        errors  : list of per-iteration relative errors
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    errors = []

    if verbose:
        header = f"{'Iter':>4}  " + "  ".join(f"{'x'+str(i+1):>12}" for i in range(n)) + f"  {'Error%':>10}"
        print(header)
        print("-" * len(header))

    for it in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_gs = (b[i] - sigma) / A[i, i]
            x[i] = lam * x_gs + (1 - lam) * x_old[i]

        # compute maximum relative error
        with np.errstate(divide='ignore', invalid='ignore'):
            err = np.max(np.abs(np.where(x != 0, (x - x_old) / x, 0))) * 100
        errors.append(err)

        if verbose:
            vals = "  ".join(f"{xi:>12.6f}" for xi in x)
            print(f"{it:>4}  {vals}  {err:>10.4f}")

        if err < tol:
            break

    return x, it, errors


# === Parameters ===
print("=" * 60)
print("Problem 11.26 — Gauss-Seidel Solver (εs = 5%)")
print("=" * 60)

A = np.array([
    [ 0.8, -0.4,  0.0],
    [-0.4,  0.8, -0.4],
    [ 0.0, -0.4,  0.8]
])
b = np.array([41.0, 25.0, 105.0])

print("\nTest case: system from Problem 11.1 (analogous to Example 11.3):")

# === Computation ===
x, n_iter, errors = gauss_seidel_solve(A, b, tol=5.0, lam=1.0)

# === Results ===
print(f"\nFinal Solution after {n_iter} iterations:")
for i, xi in enumerate(x, 1):
    print(f"  x{i} = {xi:.6f}")

x_exact = np.linalg.solve(A, b)
print("\nExact solution (numpy):")
for i, xi in enumerate(x_exact, 1):
    print(f"  x{i} = {xi:.6f}")
print("=" * 60)
