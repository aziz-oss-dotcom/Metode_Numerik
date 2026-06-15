"""
Numerical Methods for Engineers — Chapter 11
Problem 11.19: Hilbert Matrix Condition Number

Method   : Spectral condition number — ill-conditioning analysis
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def hilbert_matrix_compute(n):
    """Construct the Hilbert matrix of order n: H[i,j] = 1/(i+j-1)"""
    return np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])


# === Parameters ===
n = 10
H = hilbert_matrix_compute(n)

# construct right-hand side: row sums → exact solution x = [1,1,...,1]
b = H.sum(axis=1)

print("=" * 60)
print("Problem 11.19 — Hilbert Matrix 10×10 Condition Number")
print("=" * 60)

# === Computation ===
# compute spectral (2-norm) condition number
cond = np.linalg.cond(H)
digits_lost = np.log10(cond)

print(f"\nSpectral condition number   : {cond:.4e}")
print(f"Estimated digits of precision lost: ~{digits_lost:.1f}")
print(f"(Float64 provides ~15 digits; approximately {15 - digits_lost:.1f} digits remain)")

# solve the system
x = np.linalg.solve(H, b)
x_exact = np.ones(n)
error = np.abs(x - x_exact)

# === Results ===
print(f"\nFinal Solution (expected: all entries = 1):")
print(f"  x = {np.round(x, 6)}")
print(f"\nAbsolute errors |x - 1|:")
print(f"  max error  = {error.max():.4e}")
print(f"  mean error = {error.mean():.4e}")

print(f"""
Interpretation:
  Condition number ≈ {cond:.1e}
  log10(cond) ≈ {digits_lost:.1f} → approximately {digits_lost:.0f} significant digits are lost.
  The Hilbert matrix is severely ill-conditioned: a small perturbation
  in the right-hand side vector b can induce a large change in the solution x.
""")
print("=" * 60)
