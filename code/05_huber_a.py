import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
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
n_iter = 200_000
tol = 1e-12

a_values = [1e-1, 1e-2, 1e-3, 1e-4]
results = {}

# run grad descent for each a
for a in a_values:
    step = 1 / (N + lam / a)

    print(f"Running a = {a:.0e}")

    t0 = time.perf_counter()
    s_rec, costs = recon.gradient_descent(
        A, AH, y, lam, x0, step, n_iter, a, tol=tol
    )
    elapsed = time.perf_counter() - t0

    results[a] = {
        "costs": costs,
        "iterations": len(costs) - 1,
        "time": elapsed,
        "final_cost": costs[-1],
        "nrmse": nrmse(s_rec, s)
    }

# comparison table
print(f"\n{'a':>10} {'Iterations':>12} {'Time (s)':>12} "
      f"{'Final cost':>14} {'NRMSE':>12}")

for a in a_values:
    r = results[a]

    print(f"{a:>10.0e} {r['iterations']:>12d} "
          f"{r['time']:>12.3f} {r['final_cost']:>14.6f} "
          f"{r['nrmse']:>12.2e}")


fig, ax = plt.subplots(1, 2, figsize=(12, 5))

for a in a_values:
    costs = results[a]["costs"]
    ax[0].semilogx(
        np.arange(1, len(costs)),
        costs[1:],
        label=f"a = {a:.0e}"
    )

ax[0].axhline(18.4687, linestyle="--", color="black",
              label="BFGS")
ax[0].set_title("Effect of a on convergence")
ax[0].set_xlabel("Iteration")
ax[0].set_ylabel("Cost")
ax[0].legend()
ax[0].grid(True)

# nrmse against a
errors = [results[a]["nrmse"] for a in a_values]

ax[1].loglog(a_values, errors, "o-")
ax[1].set_title("Effect of a on reconstruction error")
ax[1].set_xlabel("Huber parameter a")
ax[1].set_ylabel("NRMSE")
ax[1].grid(True)

fig.tight_layout()

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/huber_a.pdf")

plt.close(fig)