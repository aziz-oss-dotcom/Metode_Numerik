"""
Numerical Methods for Engineers — Chapter 11
Problem 11.14: Geometric Analysis of Gauss-Seidel Iteration (Descriptive)

Method   : Graphical interpretation of Gauss-Seidel for slope = ±1
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np
import matplotlib.pyplot as plt

"""
=== SOLUTION ===

Figure 11.5 illustrates two linear equations as lines on a 2D plane,
with Gauss-Seidel operating via alternating horizontal and vertical
projections toward the intersection point (the solution).

Case: slopes = +1 and -1
  Equation 1: y =  x + c1  (slope +1)
  Equation 2: y = -x + c2  (slope -1)

Geometry:
  - The two lines are mutually perpendicular (slopes +1 and -1)
  - A unique intersection point exists (system is consistent)
  - Gauss-Seidel: each iteration alternates between horizontal and
    vertical projections, oscillating from one line to the other

Result of applying Gauss-Seidel:
  - If |slope| < 1 (for the standard iteration form), CONVERGENCE occurs.
  - For slopes = +1 and -1, the iteration OSCILLATES around the solution
    without converging — each iteration exhibits error of identical magnitude.
  - This behavior arises because the spectral radius of the iteration
    matrix equals unity, which represents the critical threshold between
    convergence and divergence.

Conclusion:
  Gauss-Seidel DOES NOT converge for systems characterized by slopes ±1
  because this configuration lies precisely on the boundary of the
  diagonal dominance convergence criterion.
"""

# === Computation ===
# Visual illustration: two lines with slope +1 and -1
x_vals = np.linspace(-5, 5, 200)

# Example: x + y = 4  and  -x + y = 0  → solution (2, 2)
# y =  -x + 4 (slope -1) from equation 1: x + y = 4
# y =   x + 0 (slope +1) from equation 2: -x + y = 0

y1 = -x_vals + 4   # slope -1
y2 =  x_vals       # slope +1

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(x_vals, y1, 'b-', label='x + y = 4 (slope = -1)')
ax.plot(x_vals, y2, 'r-', label='-x + y = 0 (slope = +1)')
ax.plot(2, 2, 'ko', markersize=10, label='Solution (2,2)')

# simulate Gauss-Seidel oscillation pattern
x_gs, y_gs = 0.0, 0.0
pts = [(x_gs, y_gs)]
for _ in range(8):
    # update x from equation 1: x = 4 - y
    x_gs = 4 - y_gs
    pts.append((x_gs, y_gs))
    # update y from equation 2: y = x
    y_gs = x_gs
    pts.append((x_gs, y_gs))

xs_path, ys_path = zip(*pts)
ax.plot(xs_path, ys_path, 'g--o', markersize=5, label='Gauss-Seidel path')

ax.set_xlim(-1, 5)
ax.set_ylim(-1, 5)
ax.axhline(0, color='k', linewidth=0.5)
ax.axvline(0, color='k', linewidth=0.5)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Problem 11.14: Gauss-Seidel with slopes ±1')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fig11_14_gauss_seidel_slopes.png', dpi=120)
plt.show()
print("Plot saved to figures/fig11_14_gauss_seidel_slopes.png")
