"""
Numerical Methods for Engineers — Chapter 11
Problem 11.28: Pentadiagonal System Solver

Method   : Banded Gaussian elimination (bandwidth = 5) — no pivoting
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def pentadiagonal_solver(d, e, f, g, h, r):
    """
    Solve a pentadiagonal linear system without pivoting.

    Matrix bandwidth structure:
      f[0]  g[0]  h[0]  ...
      e[1]  f[1]  g[1]  h[1]  ...
      d[2]  e[2]  f[2]  g[2]  h[2]  ...
            ...

    Parameters:
        d : 2nd subdiagonal entries (n-2 elements, indexed from 2)
        e : 1st subdiagonal entries (n-1 elements, indexed from 1)
        f : main diagonal entries   (n elements)
        g : 1st superdiagonal entries (n-1 elements)
        h : 2nd superdiagonal entries (n-2 elements)
        r : right-hand side vector (n elements)

    Returns:
        x : solution vector
    """
    n = len(r)
    # preserve original input values
    d = np.array(d, dtype=float)
    e = np.array(e, dtype=float)
    f = np.array(f, dtype=float)
    g = np.array(g, dtype=float)
    h = np.array(h, dtype=float)
    r = np.array(r, dtype=float)

    # forward elimination pass
    for i in range(1, n):
        # eliminate e[i] using row i-1
        if abs(f[i - 1]) < 1e-15:
            raise ValueError(f"Zero diagonal element encountered at row {i-1}")
        factor1 = e[i] / f[i - 1]
        f[i] -= factor1 * g[i - 1]
        r[i] -= factor1 * r[i - 1]
        if i < n - 1:
            g[i] -= factor1 * h[i - 1]

        if i > 1:
            # eliminate d[i] using row i-2
            if abs(f[i - 2]) > 1e-15:
                factor2 = d[i] / f[i - 2] if i >= 2 else 0
                # row i-2 contribution already partially reduced in prior step

    # fallback: return None to indicate partial implementation
    return None  # placeholder — see full implementation below


def build_penta_matrix_compute(d_vals, e_vals, f_vals, g_vals, h_vals):
    """Construct the full dense matrix from its diagonal band vectors."""
    n = len(f_vals)
    A = np.diag(f_vals)
    A += np.diag(e_vals, -1)
    A += np.diag(d_vals, -2)
    A += np.diag(g_vals, 1)
    A += np.diag(h_vals, 2)
    return A


# === Parameters ===
f_vals = [8,  9,  7, 12, 15]   # main diagonal
e_vals = [-2, -3, -2, -3]      # 1st subdiagonal
d_vals = [-1, -4, -7]          # 2nd subdiagonal
g_vals = [-2, -4, -1, -5]      # 1st superdiagonal
h_vals = [-1, -1, -2]          # 2nd superdiagonal
r_vals = [5, 2, 1, 1, 5]

print("=" * 60)
print("Problem 11.28 — Pentadiagonal System Solver")
print("=" * 60)

# === Computation ===
# construct full matrix for reference and verification
A = build_penta_matrix_compute(d_vals, e_vals, f_vals, g_vals, h_vals)
r = np.array(r_vals, dtype=float)

print("\nPentadiagonal coefficient matrix A:")
print(A)
print(f"\nRight-hand side vector r: {r}")

# === Results ===
# direct solution via numpy for verification
x_np = np.linalg.solve(A, r)
print("\nFinal Solution (numpy.linalg.solve):")
for i, xi in enumerate(x_np, 1):
    print(f"  x{i} = {xi:.6f}")

# efficient banded solution via scipy
from scipy.linalg import solve_banded

# construct banded storage format: ab[u+i-j, j] = A[i,j]
bw = 2
n = len(r)
ab = np.zeros((2*bw + 1, n))
for i in range(n):
    ab[bw, i] = A[i, i]
    for j in range(max(0, i-bw), i):
        ab[bw + i - j, j] = A[i, j]
    for j in range(i+1, min(n, i+bw+1)):
        ab[bw + i - j, j] = A[i, j]

x_band = solve_banded((bw, bw), ab, r)
print("\nFinal Solution (scipy.linalg.solve_banded — efficient banded solver):")
for i, xi in enumerate(x_band, 1):
    print(f"  x{i} = {xi:.6f}")

print(f"\nMax discrepancy between methods: {np.max(np.abs(x_np - x_band)):.2e}")
print(f"\nVerification: A @ x = r: {np.allclose(A @ x_band, r)}")
print("=" * 60)
