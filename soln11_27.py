"""
Numerical Methods for Engineers — Chapter 11
Problem 11.27: ODE to Linear System — 1D Transport Channel

Method   : Finite difference discretization of a 1D advection-diffusion-decay ODE
Reference: Chapra & Canale, 6th Edition
"""

import numpy as np
import matplotlib.pyplot as plt

# === Parameters ===
D = 2.0    # diffusion coefficient
U = 1.0    # fluid velocity
k = 0.2    # decay rate constant
c0 = 80.0  # boundary condition: c(0)
cL = 20.0  # boundary condition: c(10)
L = 10.0
n = 10     # number of spatial intervals

# === Computation ===
# Discretize [0, 10] into n intervals; n-1 interior nodes
n_pts = n - 1   # number of interior nodes
dx = L / n

# Finite difference coefficients for:
# 0 = D*(c[i-1] - 2c[i] + c[i+1])/dx² - U*(c[i+1] - c[i-1])/(2dx) - k*c[i]
a = D / dx**2 + U / (2*dx)        # coefficient of c[i-1]
b_coef = -2*D / dx**2 - k         # coefficient of c[i]  (main diagonal)
c_coef = D / dx**2 - U / (2*dx)   # coefficient of c[i+1]

print("=" * 60)
print("Problem 11.27 — ODE → Linear System (1D Transport Channel)")
print("=" * 60)
print(f"\nParameters: D={D}, U={U}, k={k}, dx={dx}")
print(f"Finite difference coefficients: a={a:.4f}, b={b_coef:.4f}, c={c_coef:.4f}")

# construct tridiagonal coefficient matrix
A = np.zeros((n_pts, n_pts))
rhs = np.zeros(n_pts)

for i in range(n_pts):
    A[i, i] = b_coef
    if i > 0:
        A[i, i-1] = a
    if i < n_pts - 1:
        A[i, i+1] = c_coef

# incorporate boundary conditions into right-hand side
rhs[0] -= a * c0
rhs[-1] -= c_coef * cL

# solve the linear system
c_interior = np.linalg.solve(A, rhs)

# assemble full concentration profile including boundaries
x_vals = np.linspace(0, L, n + 1)
c_full = np.concatenate([[c0], c_interior, [cL]])

# === Results ===
print("\nConcentration distribution:")
print(f"{'x':>6}  {'c(x)':>12}")
print("-" * 20)
for xi, ci in zip(x_vals, c_full):
    print(f"{xi:>6.1f}  {ci:>12.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x_vals, c_full, 'b-o', linewidth=2, markersize=7, label='Numerical solution')
ax.scatter([0, L], [c0, cL], color='red', zorder=5, s=100, label='Boundary conditions')
ax.set_xlabel('Distance x')
ax.set_ylabel('Concentration c(x)')
ax.set_title('Problem 11.27: Concentration Profile in 1D Transport Channel\n'
             f'D={D}, U={U}, k={k}')
ax.legend()
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('figures/fig11_27_concentration.png', dpi=120)
plt.show()
print("\nPlot saved to figures/fig11_27_concentration.png")
print("=" * 60)
