"""
Numerical Methods for Engineers — Chapter 11
Problem 11.20: Vandermonde Matrix Condition Number

Method   : Spectral condition number — comparison with Hilbert matrix
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def vandermonde_matrix_compute(x_vals):
    """
    Construct the Vandermonde matrix of order n.
    V[i,j] = x_i^(n-1-j)  (powers decreasing from left to right)
    """
    n = len(x_vals)
    V = np.zeros((n, n))
    for i, xi in enumerate(x_vals):
        for j in range(n):
            V[i, j] = xi ** (n - 1 - j)
    return V


# === Parameters ===
x_vals = [4, 2, 7, 10, 3, 5]
V = vandermonde_matrix_compute(x_vals)

# construct right-hand side: row sums → exact solution x = [1,1,...,1]
b = V.sum(axis=1)

print("=" * 60)
print("Problem 11.20 — Vandermonde Matrix 6×6 Condition Number")
print("=" * 60)
print(f"\nNode values: {x_vals}")
print(f"\nVandermonde matrix V:")
print(np.round(V, 2))

# === Computation ===
cond = np.linalg.cond(V)
digits_lost = np.log10(cond)

print(f"\nSpectral condition number   : {cond:.4e}")
print(f"Estimated digits of precision lost: ~{digits_lost:.1f}")

# solve the system
x = np.linalg.solve(V, b)
x_exact = np.ones(6)
error = np.abs(x - x_exact)

# === Results ===
print(f"\nFinal Solution (expected: all entries = 1):")
print(f"  x = {np.round(x, 6)}")
print(f"\nAbsolute errors |x - 1|:")
print(f"  max error  = {error.max():.4e}")
print(f"  mean error = {error.mean():.4e}")

print(f"""
Comparison with Hilbert 10×10 (Problem 11.19):
  Vandermonde condition number ≈ {cond:.2e}
  The degree of ill-conditioning depends on the spacing of the node values.
""")
print("=" * 60)
