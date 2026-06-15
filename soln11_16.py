"""
Numerical Methods for Engineers — Chapter 11
Problem 11.16: System Solve, Matrix Inverse, and Condition Number

Method   : Row-sum norm — condition number estimation
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np


def row_sum_norm_compute(A):
    """Row-sum (infinity) norm: maximum row absolute-value sum."""
    return np.max(np.sum(np.abs(A), axis=1))


def condition_number_compute(A):
    """Condition number based on the row-sum (infinity) norm."""
    A_inv = np.linalg.inv(A)
    return row_sum_norm_compute(A) * row_sum_norm_compute(A_inv)


def analyze(label, A, b):
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"{'─'*55}")

    # compute solution
    x = np.linalg.solve(A, b)
    print(f"  Solution x: {np.round(x, 6)}")

    # compute inverse
    A_inv = np.linalg.inv(A)
    print(f"  Inverse of A:\n{np.round(A_inv, 6)}")

    # compute condition number
    cond_rs = condition_number_compute(A)
    cond_np = np.linalg.cond(A, np.inf)  # infinity norm equivalent to row-sum norm
    print(f"  Condition number (row-sum norm): {cond_rs:.4f}")
    print(f"  Condition number (numpy inf)   : {cond_np:.4f}")
    print(f"  Verification — all x = 1: {np.allclose(x, 1.0)}")


print("=" * 60)
print("Problem 11.16 — Solve + Inverse + Condition Number")
print("=" * 60)

# === Parameters ===
# (a) 3×3 system
A_a = np.array([
    [ 1,  4,  9],
    [ 4,  9, 16],
    [ 9, 16, 25]
], dtype=float)
b_a = np.array([14, 29, 50], dtype=float)

# (b) 4×4 system
A_b = np.array([
    [ 1,  4,  9, 16],
    [ 4,  9, 16, 25],
    [ 9, 16, 25, 36],
    [16, 25, 36, 49]
], dtype=float)
b_b = np.array([30, 54, 86, 126], dtype=float)

# === Computation ===
analyze("(a) 3×3 System", A_a, b_a)
analyze("(b) 4×4 System", A_b, b_b)

# === Results ===
print("\nNote: A large condition number indicates an ill-conditioned matrix.")
print("=" * 60)
