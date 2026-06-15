"""
Numerical Methods for Engineers — Chapter 11
Problem 11.18: Electronics Production — Linear System Application

Method   : Direct solution via numpy.linalg.solve
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np

# === Parameters ===
# Material requirements per unit:
#   Transistor: 4 copper, 1 zinc, 2 glass
#   Resistor  : 3 copper, 3 zinc, 1 glass
#   Chip      : 2 copper, 1 zinc, 3 glass
#
# Available this week: 960 copper, 510 zinc, 610 glass
#
# Formulated system:
#   4T + 3R + 2C = 960  (copper)
#   1T + 3R + 1C = 510  (zinc)
#   2T + 1R + 3C = 610  (glass)

A = np.array([
    [4, 3, 2],
    [1, 3, 1],
    [2, 1, 3]
], dtype=float)

b = np.array([960, 510, 610], dtype=float)

print("=" * 60)
print("Problem 11.18 — Electronics Production")
print("=" * 60)
print("\nLinear system:")
print("  4T + 3R + 2C = 960  (copper)")
print("  1T + 3R + 1C = 510  (zinc)")
print("  2T + 1R + 3C = 610  (glass)")

# === Computation ===
x = np.linalg.solve(A, b)
T, R, C = x

# === Results ===
print(f"\nFinal Solution — production quantities for this week:")
print(f"  Transistors (T) = {T:.1f} units")
print(f"  Resistors   (R) = {R:.1f} units")
print(f"  Chips       (C) = {C:.1f} units")

# verify material usage
check = A @ x
print(f"\nVerification: material consumption vs. availability:")
print(f"  Copper : {check[0]:.1f} (available: 960)")
print(f"  Zinc   : {check[1]:.1f} (available: 510)")
print(f"  Glass  : {check[2]:.1f} (available: 610)")
print(f"\nAll materials fully consumed: {np.allclose(check, b)}")
print("=" * 60)
