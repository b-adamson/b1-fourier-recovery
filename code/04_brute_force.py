import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize
import time
import common
import recon

rng = np.random.default_rng(0)

def nrmse(s_rec, s):
    return np.linalg.norm(s_rec - s) / np.linalg.norm(s)

N = 128
s = common.spike_signal()
F = recon.dft_matrix(N)
x = np.arange(-N // 2, N // 2)

Fu_rand = F[np.sort(rng.choice(N, N // 2, replace=False))]
A, AH = common.matrix_op(Fu_rand)
y = A(s)

# optimisation params
x0 = AH(y) / N
lam = 1.0
a = 1e-2
step = 1 / (N + lam / a)
n_iter = 2000

# real-valued cost for scipy
def real_cost(v):
    z = v[:N] + 1j * v[N:]
    return float(recon.cost(z, A, y, lam))

v0 = np.concatenate((x0.real, x0.imag))



# brute force optimisation
print("Running BFGS")

t0 = time.perf_counter()
res = minimize(real_cost, v0, method="BFGS",
               options={"maxiter": 5000})
t_bf = time.perf_counter() - t0
s_bf = res.x[:N] + 1j * res.x[N:]



# gradient descent
print("Running gradient descent")

t0 = time.perf_counter()
s_rec, costs = recon.gradient_descent(
    A, AH, y, lam, x0, step, n_iter, a, tol=1e-12
)
t_gd = time.perf_counter() - t0



# comparison
print("\nBFGS:")
print(f"Time: {t_bf:.3f} s")
print(f"Final cost: {recon.cost(s_bf, A, y, lam):.6f}")
print(f"NRMSE: {nrmse(s_bf, s):.2e}")
print(f"Cost evaluations: {res.nfev}")
print(f"Success: {res.success}")
print(f"Message: {res.message}")

print("\nGradient descent:")
print(f"Time: {t_gd:.3f} s")
print(f"Final cost: {costs[-1]:.6f}")
print(f"NRMSE: {nrmse(s_rec, s):.2e}")
print(f"Iterations: {len(costs) - 1}")

print(f"\nBFGS / GD runtime ratio: {t_bf / t_gd:.2f}")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(x, np.abs(s_bf), label="BFGS")
ax.plot(x, np.abs(s_rec), label="Gradient descent")
ax.plot(x, np.abs(s), "--", label="True signal")
ax.set_title("Optimiser comparison")
ax.set_xlabel("x")
ax.set_ylabel("Signal amplitude")
ax.legend()

fig.tight_layout()

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/brute_force.pdf")

plt.close(fig)