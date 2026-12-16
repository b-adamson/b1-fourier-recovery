import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import common
import recon
import utils

rng = np.random.default_rng(0)


def nrmse(s_rec, s):
    return np.linalg.norm(s_rec - s) / np.linalg.norm(s)


# setup
N = 128
s = common.spike_signal()
F = recon.dft_matrix(N)

Fu = F[np.sort(rng.choice(N, N // 2, replace=False))]
A, AH = common.matrix_op(Fu)
y = A(s)
x0 = AH(y) / N

# optimisation params
lam = 1.0
a = 1e-3
L = N + lam / a
n_iter = 5000

c_values = [0.5, 1, 1.5, 1.9, 2.1, 3]

fig, ax = plt.subplots(figsize=(9, 6))

print(f"{'c':>6} {'Step size':>12} {'Final cost':>14} {'NRMSE':>12}")

# long run, used only as the C_min reference
_, ref_costs = recon.gradient_descent(
    A, AH, y, lam, x0, 1 / L, 10 * n_iter, a
)

runs = {}

# step size sweep
for c in c_values:
    step = c / L

    s_rec, costs = recon.gradient_descent(
        A, AH, y, lam, x0, step, n_iter, a
    )

    print(f"{c:>6.1f} {step:>12.3e} "
          f"{costs[-1]:>14.6f} {nrmse(s_rec, s):>12.3e}")

    runs[c] = costs

c_min = min(ref_costs.min(), *(costs.min() for costs in runs.values()))

for c, costs in runs.items():
    ax.semilogy(costs - c_min, label=rf"$c = {c}$")

ax.set_xlabel("Iteration")
ax.set_ylabel(r"$C - C_{\min}$")
ax.legend()
ax.grid(True)

fig.tight_layout()

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/step_size.pdf")

plt.close(fig)