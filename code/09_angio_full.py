import numpy as np
import matplotlib.pyplot as plt
import time
import common
import recon
import utils
from utils import nrmse

rng = np.random.default_rng(0)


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
utils.FIGS.mkdir(parents=True, exist_ok=True)

# convergence diagnostics at one lambda
lam_diag = np.logspace(-1, 2, 8)[5]   # 13.9
n_plot = 50_000

# long run: its final cost serves as C_min, its first n_plot steps are plotted
_, ref_costs = recon.gradient_descent(
    A, AH, y, lam_diag, x0, 1 / (n + lam_diag / a), 4 * n_plot, a
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(ref_costs[:n_plot + 1] - ref_costs.min())
ax.set_xlabel("Iteration")
ax.set_ylabel(r"$C - C_{\min}$")
ax.grid(True)
fig.savefig(utils.FIGS / "angio_convergence.pdf")
plt.close(fig)

rel_changes = np.abs(np.diff(ref_costs)) / np.maximum(
    np.abs(ref_costs[:-1]), 1e-16
)
stop = np.argmax(rel_changes < tol) if (rel_changes < tol).any() else n_plot

fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(np.arange(1, stop + 2), rel_changes[:stop + 1])
ax.axhline(1e-12, color="C3", linestyle="--",
           label=r"Strict tolerance, $10^{-12}$")
ax.axhline(1e-10, color="black", linestyle=":",
           label=r"Relaxed tolerance, $10^{-10}$")
ax.set_xlabel("Iteration")
ax.set_ylabel("Relative cost change")
ax.legend()
ax.grid(True)
fig.savefig(utils.FIGS / "angio_relative_cost.pdf")
plt.close(fig)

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
    label=rf"Best $\lambda = {utils.sig(best_lam)}$"
)

ax.set_xlabel(r"$\lambda$")
ax.set_ylabel("NRMSE")
ax.legend()
ax.grid(True)

fig.tight_layout()
fig.savefig(utils.FIGS / "angio_full_lambda.pdf")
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
ax[1].set_title(f"Zero-filled\nNRMSE = ${utils.sig(initial_error)}$")
ax[2].imshow(np.abs(S_rec), cmap="gray", vmin=0, vmax=vmax)
ax[2].set_title(rf"Reconstruction, $\lambda = {utils.sig(best_lam)}$" "\n"
                f"NRMSE = ${utils.sig(best_error)}$")
ax[3].imshow(error, cmap="gray", vmin=0, vmax=vmax)
ax[3].set_title("Absolute error")
for axis in ax:
    axis.axis("off")



fig.tight_layout()

fig.savefig(utils.FIGS / "angio_full.pdf")
plt.close(fig)

# save numerical results
utils.DATA.mkdir(parents=True, exist_ok=True)
np.savez(utils.DATA / "angio_full.npz",
         lams=lams, errors=errors, converged=converged,
         iterations=[results[lam]["iterations"] for lam in lams],
         times=[results[lam]["time"] for lam in lams],
         initial_error=initial_error, best_lam=best_lam,
         x0=x0, best_rec=best_rec, ground_truth=S, mask=mask,
         lam_diag=lam_diag, ref_costs=ref_costs, a=a, tol=tol, n_iter=n_iter)
