import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
import common
import recon

rng = np.random.default_rng(0)


def nrmse(s_rec, s):
    return np.linalg.norm(s_rec - s) / np.linalg.norm(s)

# same process as step 5 but with 

S = common.load_angio()
ny, nx = S.shape
n = ny * nx
s = common.vec(S)

print("Image shape:", S.shape)
print("Number of pixels:", n)

# random 50% sampling mask
rows = np.sort(rng.choice(n, n // 2, replace=False))
mask = np.zeros(n, dtype=bool)
mask[rows] = True
mask = mask.reshape(ny, nx)

# FFT operators
A, AH = recon.fft_op(mask)
y = A(s)
x0 = AH(y) / n

initial_error = nrmse(x0, s)
print(f"Initial NRMSE: {initial_error:.3e}")

# smallest lambda for which the all-zero image is optimal (exact L1)
lam_max = np.max(np.abs(AH(y)))
print(f"lambda_max: {lam_max:.3e}")

# optimisation params
a = 1e-3

# normal lambda sweep
tol = 1e-10
n_iter = 100_000
lams = np.logspace(0.5, 1.8, 8)

# single-lambda convergence check
# tol = 1e-12
# n_iter = 50_000
# lams = np.array([13.89495494])

results = {}
t_total = time.perf_counter()

# lambda sweep
for lam in lams:
    step = 1 / (n + lam / a)

    print(f"\nRunning lambda = {lam:.3e}")

    t0 = time.perf_counter()
    s_rec, costs = recon.gradient_descent(
        A, AH, y, lam, x0, step, n_iter, a, tol=tol
    )
    elapsed = time.perf_counter() - t0

    # diagnose convergence for lambda near 13.9
    if np.isclose(lam, 13.9, rtol=0.01):
        rel_changes = np.abs(np.diff(costs)) / np.maximum(
            np.abs(costs[:-1]), 1e-16
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.semilogy(np.maximum(rel_changes, 1e-16))
        ax.axhline(1e-12, linestyle="--", label="Strict tolerance")
        ax.axhline(1e-9, linestyle="--", label="Relaxed tolerance")

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Relative cost change")
        ax.set_title("Stopping criterion diagnostic")
        ax.legend()
        ax.grid(True)

        fig.tight_layout()
        fig.savefig("../report/figs/angio_relative_cost.pdf")
        plt.close(fig)

    results[lam] = {
        "reconstruction": s_rec,
        "nrmse": nrmse(s_rec, s),
        "iterations": len(costs) - 1,
        "time": elapsed,
        "converged": len(costs) - 1 < n_iter,
    }

    print(f"NRMSE: {results[lam]['nrmse']:.3e}")
    print(f"Iterations: {len(costs) - 1}")
    print(f"Time: {elapsed:.3f} s")

    if len(costs) - 1 == n_iter:
        print("iteration limit reached")

total_time = time.perf_counter() - t_total

# comparison table
print(f"\n{'Lambda':>12} {'lam/lam_max':>12} {'NRMSE':>12} "
      f"{'Iterations':>12} {'Time (s)':>12} {'Converged':>10}")

for lam in lams:
    r = results[lam]
    print(f"{lam:>12.3e} {lam / lam_max:>12.3e} {r['nrmse']:>12.3e} "
          f"{r['iterations']:>12d} {r['time']:>12.3f} {str(r['converged']):>10}")

# find best
errors = np.array([results[lam]["nrmse"] for lam in lams])
converged = np.array([results[lam]["converged"] for lam in lams])
if not converged.any():
    raise RuntimeError("no run converged: raise n_iter or increase lambda")
# best lambda chosen from converged runs only
best_idx = np.nanargmin(np.where(converged, errors, np.nan))
best_lam = lams[best_idx]
best_error = errors[best_idx]
best_rec = results[best_lam]["reconstruction"]

print(f"\nBest lambda: {best_lam:.3e}")
print(f"Best NRMSE: {best_error:.3e}")
print(f"Total runtime: {total_time:.3f} s")

# output directory
Path("../report/figs").mkdir(parents=True, exist_ok=True)

# lambda sweep plot
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogx(lams, errors, "-", color="C0")
ax.semilogx(lams[converged], errors[converged], "o", color="C0",
            label="NRMSE (converged)")
if (~converged).any():
    ax.semilogx(lams[~converged], errors[~converged], "o", color="C0",
                markerfacecolor="none", label="not converged")
ax.axvline(
    best_lam, linestyle="--", color="black",
    label=f"Best lambda = {best_lam:.3e}"
)
ax.axhline(
    initial_error, linestyle=":", color="gray",
    label="Zero-filled NRMSE"
)

ax.set_xlabel(r"$\lambda$")
ax.set_ylabel("NRMSE")
ax.set_title("Full-resolution angiogram: lambda sweep")
ax.legend()
ax.grid(True)

fig.tight_layout()
fig.savefig("../report/figs/angio_full_lambda.pdf")
plt.close(fig)




S0 = common.unvec(x0, (ny, nx))
S_rec = common.unvec(best_rec, (ny, nx))
error = common.unvec(np.abs(best_rec - s), (ny, nx))

# comparison
fig, ax = plt.subplots(1, 4, figsize=(14, 4))

vmax = np.abs(S).max()

ax[0].imshow(np.abs(S), cmap="gray", vmin=0, vmax=vmax)
ax[0].set_title("Ground truth")
ax[1].imshow(np.abs(S0), cmap="gray", vmin=0, vmax=vmax)
ax[1].set_title(f"Zero-filled\nNRMSE = {initial_error:.3e}")
ax[2].imshow(np.abs(S_rec), cmap="gray", vmin=0, vmax=vmax)
ax[2].set_title(f"Reconstruction\nNRMSE = {best_error:.3e}")
ax[3].imshow(error, cmap="gray", vmin=0, vmax=vmax)
ax[3].set_title("Absolute error")
for axis in ax:
    axis.axis("off")



fig.suptitle(f"Full-resolution reconstruction: lambda = {best_lam:.3e}")
fig.tight_layout()

fig.savefig("../report/figs/angio_full.pdf")
plt.close(fig)