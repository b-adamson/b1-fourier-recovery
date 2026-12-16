import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import common
import recon
import utils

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

# grad descent
s_rec, costs = recon.gradient_descent(
    A, AH, y, lam, x0, step, n_iter, a, tol=1e-12
)

# longer run without a stopping tolerance, used only as the C_min reference
_, ref_costs = recon.gradient_descent(
    A, AH, y, lam, x0, step, 5000, a
)
c_min = ref_costs.min()

print(f"Initial NRMSE: {nrmse(x0, s):.2e}")
print(f"Reconstructed NRMSE: {nrmse(s_rec, s):.2e}")
print("Original spike at x = 23:", s[x == 23])
print("Recovered spike at x = 23:", np.abs(s_rec[x == 23]))
print("Iterations:", len(costs) - 1)

fig, ax = plt.subplots(2, 1, figsize=(10, 7))

ax[0].plot(x, np.abs(x0), label="Initial guess")
ax[0].plot(x, np.abs(s_rec), label="Optimised reconstruction")
ax[0].plot(x, np.abs(s), "--", label="True signal")
ax[0].set_xlabel("x")
ax[0].set_ylabel("Signal amplitude")
ax[0].legend()

ax[1].semilogy(np.arange(len(costs)), costs - c_min)
ax[1].set_xlabel("Iteration")
ax[1].set_ylabel(r"$C - C_{\min}$")
ax[1].grid(True)

fig.tight_layout()

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/reconstruction.pdf")

plt.close(fig)