import numpy as np
import matplotlib.pyplot as plt
import time
import common
import recon
import utils
from utils import nrmse


N = 128
s = common.spike_signal()
F = recon.dft_matrix(N)
lams = np.logspace(-2.5, 1.5, 12)
n_seeds = 3

# optimisation params
a = 1e-3
tol = 1e-12
n_iter = 200_000

errors = np.zeros((n_seeds, len(lams)))
iterations = np.zeros((n_seeds, len(lams)), dtype=int)

t0 = time.perf_counter()

# loop over random masks
for seed in range(n_seeds):
    rng = np.random.default_rng(seed)

    Fu_rand = F[np.sort(
        rng.choice(N, N // 2, replace=False)
    )]

    A, AH = common.matrix_op(Fu_rand)
    y = A(s)
    x0 = AH(y) / N

    # sweep lambda
    for i, lam in enumerate(lams):
        step = 1 / (N + lam / a)

        s_rec, costs = recon.gradient_descent(
            A, AH, y, lam, x0, step, n_iter, a, tol=tol
        )

        errors[seed, i] = nrmse(s_rec, s)
        iterations[seed, i] = len(costs) - 1

        print(
            f"Seed: {seed}, "
            f"lambda: {lam:.3e}, "
            f"NRMSE: {errors[seed, i]:.3e}, "
            f"Iterations: {iterations[seed, i]}",
        )

converged = iterations < n_iter # bool check for convergence
errors_c = np.where(converged, errors, np.nan)
mean_errors = np.nanmean(errors_c, axis=0)
std_errors = np.nanstd(errors_c, axis=0)

best_idx = np.nanargmin(mean_errors)
best_lam = lams[best_idx]
best_error = mean_errors[best_idx]

print(f"\nSmallest-error lambda: {best_lam:.3e}")
print(f"Mean NRMSE: {best_error:.3e}")
print(f"Standard deviation: {std_errors[best_idx]:.3e}")
print(f"Total runtime: {time.perf_counter() - t0:.2f} s")
print(f"Runs reaching iteration limit: "
      f"{np.sum(iterations == n_iter)}")

# plot results
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

ax[0].errorbar(
    lams, mean_errors, yerr=std_errors,
    fmt="o-", capsize=3, label="Mean NRMSE"
)

ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel(r"$\lambda$")
ax[0].set_ylabel("NRMSE")
ax[0].legend()
ax[0].grid(True)

ax[1].loglog(lams, iterations.mean(axis=0), "o-")
ax[1].set_xlabel(r"$\lambda$")
ax[1].set_ylabel("Iterations to converge")
ax[1].grid(True)

fig.tight_layout()

utils.FIGS.mkdir(parents=True, exist_ok=True)
fig.savefig(utils.FIGS / "lambda_sweep.pdf")

plt.close(fig)

# save numerical results
utils.DATA.mkdir(parents=True, exist_ok=True)
np.savez(utils.DATA / "lambda_sweep.npz",
         lams=lams, errors=errors, iterations=iterations,
         converged=converged, a=a, tol=tol, n_iter=n_iter)
