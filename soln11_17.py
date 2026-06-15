"""
Numerical Methods for Engineers — Chapter 11
Problem 11.17: Nonlinear System Solution via scipy.optimize

Method   : Nonlinear root finding — fsolve / basin of attraction analysis
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt


def equations(vars):
    x, y = vars
    f = 4 - y - 2*x**2
    g = 8 - y**2 - 4*x
    return [f, g]


print("=" * 60)
print("Problem 11.17 — Nonlinear System (SciPy fsolve)")
print("=" * 60)

# === Computation ===
# (a) locate all solutions using a grid of initial guesses
solutions = []
for x0 in np.linspace(-6, 6, 25):
    for y0 in np.linspace(-6, 6, 25):
        try:
            sol = fsolve(equations, [x0, y0], full_output=True)
            x_sol, info, ier, msg = sol
            if ier == 1:  # converged
                res = np.max(np.abs(equations(x_sol)))
                if res < 1e-8:
                    # check for duplicate solutions
                    is_new = all(np.linalg.norm(x_sol - s) > 1e-4 for s in solutions)
                    if is_new:
                        solutions.append(x_sol)
        except Exception:
            pass

# === Results ===
print(f"\n(a) Number of solutions found: {len(solutions)}")
for i, s in enumerate(solutions, 1):
    print(f"  Solution {i}: x = {s[0]:.6f}, y = {s[1]:.6f}")
    # verify residuals
    f_val = 4 - s[1] - 2*s[0]**2
    g_val = 8 - s[1]**2 - 4*s[0]
    print(f"    f(x,y) = {f_val:.2e}, g(x,y) = {g_val:.2e}")

# (b) convergence map — basin of attraction
print("\n(b) Computing basin of attraction map...")
N = 60
x_range = np.linspace(-6, 6, N)
y_range = np.linspace(-6, 6, N)
basin = np.zeros((N, N))

for i, x0 in enumerate(x_range):
    for j, y0 in enumerate(y_range):
        try:
            sol = fsolve(equations, [x0, y0], full_output=True)
            x_sol, _, ier, _ = sol
            if ier == 1 and np.max(np.abs(equations(x_sol))) < 1e-6:
                # identify which solution was reached
                for k, s in enumerate(solutions):
                    if np.linalg.norm(x_sol - s) < 0.1:
                        basin[j, i] = k + 1
                        break
        except Exception:
            pass

plt.figure(figsize=(7, 6))
plt.contourf(x_range, y_range, basin, levels=[-0.5, 0.5, 1.5, 2.5],
             colors=['white', 'skyblue', 'salmon'], alpha=0.8)
for i, s in enumerate(solutions, 1):
    plt.plot(s[0], s[1], 'k*', markersize=15, label=f"Solution {i}: ({s[0]:.2f},{s[1]:.2f})")
plt.colorbar(label='Solution')
plt.xlabel('x₀ (initial guess)')
plt.ylabel('y₀ (initial guess)')
plt.title('Basin of Attraction — Problem 11.17')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fig11_17_basin.png', dpi=120)
plt.show()
print("Plot saved to figures/fig11_17_basin.png")
print("=" * 60)
