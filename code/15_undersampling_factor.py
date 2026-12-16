import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import structural_similarity
import time
import common
import recon
import utils


def nrmse(s_rec, s):
    return np.linalg.norm(s_rec - s) / np.linalg.norm(s)


def ssim(s_rec, S):
    return structural_similarity(
        np.abs(s_rec).reshape(S.shape),
        np.abs(S), data_range=np.abs(S).max()
    )


def uniform_mask(ny, nx, m, rng):
    mask = np.zeros(ny * nx, dtype=bool)
    mask[rng.choice(ny * nx, m, replace=False)] = True
    return mask.reshape(ny, nx)


def central_mask(ny, nx, m, rng):
    mask = np.zeros((ny, nx), dtype=bool)
    cy, cx = ny // 2, nx // 2
    mask[cy-10:cy+10, cx-10:cx+10] = True

    flat = mask.ravel()
    flat[rng.choice(np.flatnonzero(~flat), m - flat.sum(), replace=False)] = True
    return mask


# setup
S = common.load_angio()
ny, nx = S.shape
n = ny * nx
s = common.vec(S)
vmax = np.abs(S).max()

# optimisation params
a = 1e-3
tol = 1e-10
n_iter = 150_000
n_seeds = 2

R_values = np.array([2, 3, 4, 6, 8])
lams = np.logspace(1, 3, 5)

patterns = {
    "Central square": central_mask,
    "Uniform random": uniform_mask
}

names = list(patterns)
shape = (len(patterns), len(R_values), n_seeds, len(lams))
errors = np.zeros(shape)
scores = np.zeros(shape)
iterations = np.zeros(shape, dtype=int)
recs = np.zeros((*shape, n), dtype=complex)

t_total = time.perf_counter()

# reconstruction experiments
for p, (name, mask_fn) in enumerate(patterns.items()):
    for j, R in enumerate(R_values):
        m = n // R

        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            mask = mask_fn(ny, nx, m, rng)
            assert mask.sum() == m

            A, AH = recon.fft_op(mask)
            y = A(s)
            x0 = AH(y) / n

            for i, lam in enumerate(lams):
                step = 1 / (n + lam / a)

                s_rec, costs = recon.gradient_descent(
                    A, AH, y, lam, x0, step,
                    n_iter, a, tol=tol
                )

                errors[p, j, seed, i] = nrmse(s_rec, s)
                scores[p, j, seed, i] = ssim(s_rec, S)
                iterations[p, j, seed, i] = len(costs) - 1
                recs[p, j, seed, i] = s_rec

                print(
                    f"{name}, R={R}, seed={seed}, "
                    f"lambda={lam:.2e}, "
                    f"NRMSE={errors[p, j, seed, i]:.3e}, "
                    f"SSIM={scores[p, j, seed, i]:.4f}, "
                    f"iterations={len(costs)-1}",
                    flush=True
                )

                if len(costs) - 1 == n_iter:
                    print("Iteration limit reached")

# choose best lambda using mean nrmse across seeds
converged = iterations < n_iter
errors_c = np.where(converged, errors, np.nan)
best_idx = np.nanargmin(np.nanmean(errors_c, axis=2), axis=2)
best_lams = lams[best_idx]
best_errors = np.zeros(shape[:3])
best_scores = np.zeros(shape[:3])
best_recs = np.zeros((*shape[:3], n), dtype=complex)

for p in range(len(patterns)):
    for j in range(len(R_values)):
        i = best_idx[p, j]
        best_errors[p, j] = errors[p, j, :, i]
        best_scores[p, j] = scores[p, j, :, i]
        best_recs[p, j] = recs[p, j, :, i]

        if i in (0, len(lams)-1):
            print(f"Warning: {names[p]}, R={R_values[j]}, "
                  "optimum at lambda grid boundary")

        if np.any(iterations[p, j, :, i] == n_iter):
            print(f"Warning: {names[p]}, R={R_values[j]}, "
                  "selected run reached iteration limit")

mean_errors = best_errors.mean(axis=2)
std_errors = best_errors.std(axis=2)
mean_scores = best_scores.mean(axis=2)
std_scores = best_scores.std(axis=2)

# comparison table
print(f"\n{'Pattern':<20} {'R':>4} {'Lambda':>10} "
      f"{'NRMSE':>12} {'SSIM':>10}")

for p, name in enumerate(names):
    for j, R in enumerate(R_values):
        print(f"{name:<20} {R:>4} {best_lams[p,j]:>10.2e} "
              f"{mean_errors[p,j]:>12.3e} "
              f"{mean_scores[p,j]:>10.4f}")

print(f"\nTotal runtime: {time.perf_counter()-t_total:.2f}s")

Path("../report/figs").mkdir(parents=True, exist_ok=True)
Path("../report/data").mkdir(parents=True, exist_ok=True)
np.savez("../report/data/undersampling_factor.npz",
         names=names, R_values=R_values, lams=lams,
         errors=errors, scores=scores, iterations=iterations,
         best_lams=best_lams, best_errors=best_errors,
         best_scores=best_scores, best_recs=best_recs,
         ground_truth=S, a=a, tol=tol, n_iter=n_iter)

# quality against undersampling factor
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

for p, name in enumerate(names):
    ax[0].errorbar(R_values, mean_errors[p],
                   yerr=std_errors[p], fmt="o-",
                   capsize=4, label=name)

    ax[1].errorbar(R_values, mean_scores[p],
                   yerr=std_scores[p], fmt="o-",
                   capsize=4, label=name)
ax[0].set_ylabel("Mean NRMSE")
ax[1].set_ylabel("Mean SSIM")
ax[0].axhline(0.1, color="gray", linestyle="--", label="NRMSE = 0.1")
ax[1].axhline(0.9, color="gray", linestyle="--", label="SSIM = 0.9")

for axis in ax:
    axis.set_xlabel("Undersampling factor R")
    axis.set_xticks(R_values)
    axis.legend()
    axis.grid(True)

fig.tight_layout()
fig.savefig("../report/figs/undersampling_factor.pdf")
plt.close(fig)

# central-square reconstructions
fig, ax = plt.subplots(1, len(R_values)+1, figsize=(16, 4))

ax[0].imshow(np.abs(S), cmap="gray", vmin=0, vmax=vmax)
ax[0].set_title("Ground truth")

for j, R in enumerate(R_values):
    img = common.unvec(best_recs[0, j, 0], (ny, nx))
    ax[j+1].imshow(np.abs(img), cmap="gray", vmin=0, vmax=vmax)
    ax[j+1].set_title(
        f"R = {R}\n"
        f"NRMSE = ${utils.sig(best_errors[0,j,0])}$\n"
        f"SSIM = ${utils.sig(best_scores[0,j,0])}$"
    )

for axis in ax:
    axis.axis("off")

fig.tight_layout()
fig.savefig("../report/figs/undersampling_factor_images.pdf")
plt.close(fig)