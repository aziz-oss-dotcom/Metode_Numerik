"""
Numerical Methods for Engineers — Chapter 11
Problem 11.22: Formulate and Solve a Linear System

Method   : Direct solution, transpose, and matrix inverse
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np

print("=" * 60)
print("Problem 11.22 — System Formulation and Solution")
print("=" * 60)

print("""
Step-by-step: rearrange each equation into standard form:

Equation 1: 50 = 5x3 - 7x2
  →  0·x1 - 7·x2 + 5·x3 = 50

Equation 2: 4x2 + 7x3 + 30 = 0
  →  0·x1 + 4·x2 + 7·x3 = -30

Equation 3: x1 - 7x3 = 40 - 3x2 + 5x1
  →  x1 - 5x1 + 3x2 - 7x3 = 40
  → -4x1 + 3x2 - 7x3 = 40
""")

# === Parameters ===
A = np.array([
    [ 0, -7,  5],
    [ 0,  4,  7],
    [-4,  3, -7]
], dtype=float)
b = np.array([50, -30, 40], dtype=float)

print("Coefficient matrix A:")
print(A)
print(f"\nRight-hand side vector b: {b}")

# === Computation ===
x = np.linalg.solve(A, b)

# compute transpose
A_T = A.T

# compute inverse
A_inv = np.linalg.inv(A)

# === Results ===
print(f"\nFinal Solution:")
for i, xi in enumerate(x, 1):
    print(f"  x{i} = {xi:.6f}")

print(f"\nTranspose A^T:")
print(A_T)

print(f"\nInverse A^(-1):")
print(np.round(A_inv, 6))

print(f"\nVerification: A @ x = b:")
print(f"  A @ x = {np.round(A @ x, 4)}")
print(f"  b     = {b}")
print("=" * 60)
