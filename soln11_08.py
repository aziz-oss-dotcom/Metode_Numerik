"""
Numerical Methods for Engineers — Chapter 11
Problem 11.8: Gauss-Seidel Iteration with Overrelaxation

Method   : Gauss-Seidel / SOR (Successive Over-Relaxation)
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def gauss_seidel_solve(A, b, x0=None, tol=0.05, max_iter=100, lam=1.0):
    """
    Gauss-Seidel iteration with successive over-relaxation (SOR).

    Parameters:
        A       : coefficient matrix
        b       : right-hand side vector
        x0      : initial guess (default: zero vector)
        tol     : relative error tolerance (%)
        max_iter: maximum number of iterations
        lam     : relaxation factor (lam=1 reduces to standard Gauss-Seidel)

    Returns:
        x       : solution vector
        history : iteration history records
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    history = []

    for it in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            # compute Gauss-Seidel update value
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_gs = (b[i] - sigma) / A[i, i]
            # apply relaxation factor
            x[i] = lam * x_gs + (1 - lam) * x_old[i]

        # compute maximum relative error
        err = np.max(np.abs((x - x_old) / (x + 1e-15))) * 100
        history.append({'iter': it, 'x': x.copy(), 'err': err})

        if err < tol:
            print(f"  Converged at iteration {it}, error = {err:.4f}%")
            break
    else:
        print(f"  Did not converge within {max_iter} iterations")

    return x, history


# === Parameters ===
A = np.array([
    [ 0.8, -0.4,  0.0],
    [-0.4,  0.8, -0.4],
    [ 0.0, -0.4,  0.8]
])
b = np.array([41.0, 25.0, 105.0])

print("=" * 60)
print("Problem 11.8 — Gauss-Seidel + Overrelaxation (λ=1.2)")
print("=" * 60)
print("\nGauss-Seidel iterations (εs=5%, λ=1.2):")

# === Computation ===
x, history = gauss_seidel_solve(A, b, tol=5.0, lam=1.2)

print(f"\n{'Iter':>4}  {'x1':>12}  {'x2':>12}  {'x3':>12}  {'Error%':>10}")
print("-" * 57)
for h in history:
    print(f"{h['iter']:>4}  {h['x'][0]:>12.6f}  {h['x'][1]:>12.6f}  {h['x'][2]:>12.6f}  {h['err']:>10.4f}")

# === Results ===
print("\nFinal Solution:")
for i, xi in enumerate(x, 1):
    print(f"  x{i} = {xi:.6f}")

x_exact = np.linalg.solve(A, b)
print("\nExact solution (numpy):")
for i, xi in enumerate(x_exact, 1):
    print(f"  x{i} = {xi:.6f}")
print("=" * 60)
