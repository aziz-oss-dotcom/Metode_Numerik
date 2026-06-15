"""
Numerical Methods for Engineers — Chapter 11
Problem 11.21: Augmented Matrix [A | I]

Method   : Matrix augmentation — single-line Python equivalent of MATLAB syntax
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np

# === Parameters ===
# Example coefficient matrix (arbitrary size)
A = np.array([
    [2, 1, -1],
    [-3, -1, 2],
    [-2, 1, 2]
], dtype=float)

print("=" * 60)
print("Problem 11.21 — Augmented Matrix [A | I]")
print("=" * 60)

print("\nCoefficient matrix A:")
print(A)

# === Computation ===
# construct augmented matrix [A | I] — single-line expression
Aug = np.hstack([A, np.eye(A.shape[0])])

print("\nAugmented matrix [A | I] (single-line Python):")
print("  Aug = np.hstack([A, np.eye(A.shape[0])])")
print()
print(Aug)

print("""
Equivalence note:
  MATLAB  : [Aug] = [A, eye(size(A))]
  Python  : Aug = np.hstack([A, np.eye(A.shape[0])])

  The augmented matrix serves as the starting configuration for
  Gauss-Jordan elimination to compute A^-1:
  [A | I] → row operations → [I | A^-1]
""")

# === Results ===
# compute inverse via numpy for verification
A_inv = np.linalg.inv(A)
print("Inverse of A (verification):")
print(np.round(A_inv, 6))
print("=" * 60)
