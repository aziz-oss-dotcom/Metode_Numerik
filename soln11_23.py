"""
Numerical Methods for Engineers — Chapter 11
Problem 11.23: Operation Count Comparison — Thomas vs Gauss Elimination

Method   : Floating-point operation analysis as a function of system size n
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np
import matplotlib.pyplot as plt


def ops_gauss_compute(n):
    """
    Operation count for Gauss elimination (no partial pivoting):
    Forward elimination: ~(2n³ + 3n² - 5n) / 6  ≈ (2/3)n³
    Backward substitution: ~n²
    Total: (2n³ + 3n² - 5n)/6 + (n² + n)/2
    (Chapra Sec 9.2.1)
    """
    return (2*n**3 + 3*n**2 - 5*n) / 6 + (n**2 + n) / 2


def ops_thomas_compute(n):
    """
    Operation count for the Thomas algorithm applied to a tridiagonal n×n system:
    Forward elimination: 2*(n-1) operations
    Backward substitution: 2*(n-1) + 1 operations
    Total ≈ 5n - 4  (linear in n)
    """
    return 5*n - 4


# === Parameters ===
n_vals = np.arange(2, 21)
ops_g = [ops_gauss_compute(n) for n in n_vals]
ops_t = [ops_thomas_compute(n) for n in n_vals]

# === Computation ===
print("=" * 60)
print("Problem 11.23 — Operation Count: Thomas vs Gauss Elimination")
print("=" * 60)
print(f"\n{'n':>4}  {'Thomas':>10}  {'Gauss':>12}  {'Ratio G/T':>12}")
print("-" * 45)
for n, t, g in zip(n_vals, ops_t, ops_g):
    print(f"{n:>4}  {t:>10.0f}  {g:>12.0f}  {g/t:>12.1f}x")

# === Results ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(n_vals, ops_g, 'b-o', label='Gauss Elimination O(n³)', linewidth=2)
ax1.plot(n_vals, ops_t, 'r-s', label='Thomas Algorithm O(n)', linewidth=2)
ax1.set_xlabel('System size n')
ax1.set_ylabel('Operation count')
ax1.set_title('Problem 11.23: Thomas vs Gauss Elimination')
ax1.legend()
ax1.grid(True, alpha=0.4)

ax2.semilogy(n_vals, ops_g, 'b-o', label='Gauss O(n³)', linewidth=2)
ax2.semilogy(n_vals, ops_t, 'r-s', label='Thomas O(n)', linewidth=2)
ax2.set_xlabel('System size n')
ax2.set_ylabel('Operation count (log scale)')
ax2.set_title('Comparison (Log Scale)')
ax2.legend()
ax2.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('figures/fig11_23_operations.png', dpi=120)
plt.show()
print("\nPlot saved to figures/fig11_23_operations.png")
print("=" * 60)
