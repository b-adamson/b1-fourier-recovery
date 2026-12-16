import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
import common
import recon


def nrmse(s_rec, s):
    return np.linalg.norm(s_rec - s) / np.linalg.norm(s)


def uniform_mask(ny, nx, m, rng):
    mask = np.zeros(ny * nx, dtype=bool)
    mask[rng.choice(ny * nx, m, replace=False)] = True
    return mask.reshape(ny, nx)


def central_mask(ny, nx, m, rng):
    mask = np.zeros((ny, nx), dtype=bool)
    cy, cx = ny // 2, nx // 2
    mask[cy-10:cy+10, cx-10:cx+10] = True
    flat = mask.ravel()
    flat[rng.choice(np.flatnonzero(~flat),
                    m - flat.sum(), replace=False)] = True
    return mask


def variable_density_mask(ny, nx, m, rng):
    Y, X = np.meshgrid(np.arange(ny) - ny // 2,
                       np.arange(nx) - nx // 2, indexing="ij")
    p = (np.exp(-(X**2 + Y**2) / (2 * 15**2)) + 0.05).ravel()
    mask = np.zeros(ny * nx, dtype=bool)
    mask[rng.choice(ny * nx, m, replace=False, p=p/p.sum())] = True
    return mask.reshape(ny, nx)


def line_mask(ny, nx, m, rng):
    ky = np.arange(ny) - ny // 2
    p = np.exp(-ky**2 / (2 * 15**2)) + 0.05
    mask = np.zeros((ny, nx), dtype=bool)
    mask[rng.choice(ny, m // nx, replace=False, p=p/p.sum()), :] = True
    return mask


# setup
S = common.load_angio()
ny, nx = S.shape
n = ny * nx
s = common.vec(S)
K = common.fft2c(S)
vmax = np.abs(S).max()
total_energy = np.sum(np.abs(K)**2)

Path("../report/figs").mkdir(parents=True, exist_ok=True)
Path("../report/data").mkdir(parents=True, exist_ok=True)

# k-space investigation
centre = np.zeros((ny, nx), dtype=bool)
cy, cx = ny // 2, nx // 2
centre[cy-10:cy+10, cx-10:cx+10] = True

S_centre = common.ifft2c(K * centre)
S_outside = common.ifft2c(K * ~centre)

print(f"Centre sampling fraction: {centre.mean():.2%}")
print(f"Centre energy: {np.sum(np.abs(K[centre])**2)/total_energy:.2%}")
print(f"Outside energy: {np.sum(np.abs(K[~centre])**2)/total_energy:.2%}")

fig, ax = plt.subplots(1, 4, figsize=(14, 4))

images = [S, np.log10(np.abs(K) + 1e-12), S_centre, S_outside]
titles = ["Ground truth", "Log k-space magnitude",
          "Centre only", "Outside only"]

for i, (img, title) in enumerate(zip(images, titles)):
    if i == 1:
        ax[i].imshow(img, cmap="viridis")
    else:
        ax[i].imshow(np.abs(img), cmap="gray", vmin=0, vmax=vmax)
    ax[i].set_title(title)
    ax[i].axis("off")

fig.tight_layout()
fig.savefig("../report/figs/kspace_analysis.pdf")
plt.close(fig)

# sampling and optimisation params
m = n // 3
n_seeds = 3
a = 1e-3
tol = 1e-10
n_iter = 150_000
lams = np.logspace(1, 2.7, 6)   # 10 to ~500

# preliminary experiment
# n_seeds = 1
# lams = np.logspace(0.5, 2, 3)

patterns = {
    "Uniform random": uniform_mask,
    "Central square": central_mask,
    "Variable density": variable_density_mask,
    "Variable-density lines": line_mask
}

names = list(patterns)
shape = (len(patterns), n_seeds, len(lams))

errors = np.zeros(shape)
iterations = np.zeros(shape, dtype=int)
times = np.zeros(shape)
energies = np.zeros(shape[:2])
initial_errors = np.zeros(shape[:2])
masks = np.zeros((*shape[:2], ny, nx), dtype=bool)
recs = np.zeros((*shape, n), dtype=complex)

t_total = time.perf_counter()

# reconstruction experiments
for p, (name, mask_fn) in enumerate(patterns.items()):
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        mask = mask_fn(ny, nx, m, rng)
        assert mask.sum() == m

        masks[p, seed] = mask
        energies[p, seed] = np.sum(np.abs(K[mask])**2) / total_energy

        A, AH = recon.fft_op(mask)
        y = A(s)
        x0 = AH(y) / n
        initial_errors[p, seed] = nrmse(x0, s)

        print(f"{name}, seed={seed}: energy={energies[p, seed]:.2%}, "
              f"centre sampled={mask[ny // 2, nx // 2]}, "
              f"zero-filled NRMSE={initial_errors[p, seed]:.3e}", flush=True)

        for i, lam in enumerate(lams):
            step = 1 / (n + lam / a)
            t0 = time.perf_counter()

            s_rec, costs = recon.gradient_descent(
                A, AH, y, lam, x0, step, n_iter, a, tol=tol
            )

            times[p, seed, i] = time.perf_counter() - t0
            errors[p, seed, i] = nrmse(s_rec, s)
            iterations[p, seed, i] = len(costs) - 1
            recs[p, seed, i] = s_rec

            print(f"{name}, seed={seed}, lambda={lam:.3e}, "
                  f"NRMSE={errors[p, seed, i]:.3e}, "
                  f"iterations={len(costs)-1}, "
                  f"time={times[p, seed, i]:.2f}s", flush=True)

            if len(costs) - 1 == n_iter:
                print("Iteration limit reached")

    # save raw results after each pattern so a stopped run keeps its data
    np.savez("../report/data/sampling_patterns_partial.npz",
             names=names, lams=lams, completed=p + 1, errors=errors,
             iterations=iterations, times=times, energies=energies,
             initial_errors=initial_errors, masks=masks)

# choose best lambda per pattern using mean NRMSE
# exclude runs that hit the iteration limit
converged = iterations < n_iter
errors_c = np.where(converged, errors, np.nan)
mean_errors = np.nanmean(errors_c, axis=1)
best_idx = np.nanargmin(mean_errors, axis=1)
best_lams = lams[best_idx]

best_errors = np.array([errors[p, :, i] for p, i in enumerate(best_idx)])
best_recs = np.array([recs[p, :, i] for p, i in enumerate(best_idx)])

means = best_errors.mean(axis=1)
stds = best_errors.std(axis=1)

print(f"\nSampling fraction: {m/n:.2%}")
print(f"{'Pattern':<25} {'Energy':>10} {'Lambda':>10} "
      f"{'Initial':>10} {'NRMSE':>10} {'Std':>10}")

for p, name in enumerate(names):
    print(f"{name:<25} {energies[p].mean():>10.2%} "
          f"{best_lams[p]:>10.3e} {initial_errors[p].mean():>10.3e} "
          f"{means[p]:>10.3e} {stds[p]:>10.3e}")

    if best_idx[p] in (0, len(lams)-1):
        print("Warning: optimum at lambda grid boundary")

    if np.any(iterations[p, :, best_idx[p]] == n_iter):
        print("Warning: selected runs reached iteration limit")

print(f"\nBest pattern: {names[np.argmin(means)]}")
print(f"Total runtime: {time.perf_counter()-t_total:.2f}s")

# masks and reconstructions (seed 0)
fig, ax = plt.subplots(2, 4, figsize=(14, 7))

for p, name in enumerate(names):
    ax[0, p].imshow(masks[p, 0], cmap="gray", vmin=0, vmax=1)
    ax[0, p].set_title(f"{name}\nEnergy: {energies[p, 0]:.1%}")

    img = common.unvec(best_recs[p, 0], (ny, nx))
    ax[1, p].imshow(np.abs(img), cmap="gray", vmin=0, vmax=vmax)
    ax[1, p].set_title(f"NRMSE = {best_errors[p, 0]:.3e}")

    ax[0, p].axis("off")
    ax[1, p].axis("off")

fig.tight_layout()
fig.savefig("../report/figs/sampling_patterns.pdf")
plt.close(fig)

# NRMSE comparison
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(names, means, yerr=stds, capsize=5)
ax.set_ylabel("Mean NRMSE")
ax.set_title("Sampling pattern comparison")
ax.tick_params(axis="x", rotation=15)
ax.grid(True, axis="y")
fig.tight_layout()
fig.savefig("../report/figs/sampling_nrmse.pdf")
plt.close(fig)

# save results
np.savez("../report/data/sampling_patterns.npz",
         names=names, lams=lams, errors=errors,
         iterations=iterations, times=times,
         converged=iterations < n_iter,
         energies=energies, initial_errors=initial_errors,
         best_lams=best_lams, best_errors=best_errors,
         masks=masks, best_recs=best_recs, ground_truth=S,
         a=a, tol=tol, n_iter=n_iter, sampling_fraction=m/n)