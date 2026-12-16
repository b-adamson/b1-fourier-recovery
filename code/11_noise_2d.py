import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
import common
import recon

rng = np.random.default_rng(0)
noise_rng = np.random.default_rng(42)


def nrmse(s_rec, s):
    return np.linalg.norm(s_rec - s) / np.linalg.norm(s)


# load full-resolution angiogram
S = common.load_angio()
ny, nx = S.shape
n = ny * nx
s = common.vec(S)

# random 50% sampling mask
rows = np.sort(rng.choice(n, n // 2, replace=False))
mask = np.zeros(n, dtype=bool)
mask[rows] = True
mask = mask.reshape(ny, nx)

A, AH = recon.fft_op(mask)
y = A(s)
m = len(y)

# optimisation params
a = 1e-3
tol = 1e-10
n_iter = 100_000
lams = np.logspace(1, 2.5, 6)

# noise params
snrs = [30, 20]
rms_y = np.sqrt(np.mean(np.abs(y)**2))

noise_base = (
    noise_rng.standard_normal(m)
    + 1j * noise_rng.standard_normal(m)
) / np.sqrt(2)

results = {}
t_total = time.perf_counter()

# loop over noise levels
for snr in snrs:
    sigma = rms_y / 10**(snr / 20)
    y_noisy = y + sigma * noise_base

    x0 = AH(y_noisy) / n
    initial_error = nrmse(x0, s)

    errors = np.zeros(len(lams))
    iterations = np.zeros(len(lams), dtype=int)
    times = np.zeros(len(lams))
    reconstructions = []

    print(f"\nRunning SNR = {snr} dB")
    print(f"Sigma: {sigma:.3e}")
    print(f"Zero-filled NRMSE: {initial_error:.3e}")

    # lambda sweep
    for i, lam in enumerate(lams):
        step = 1 / (n + lam / a)

        t0 = time.perf_counter()

        s_rec, costs = recon.gradient_descent(
            A, AH, y_noisy, lam, x0,
            step, n_iter, a, tol=tol
        )

        times[i] = time.perf_counter() - t0
        errors[i] = nrmse(s_rec, s)
        iterations[i] = len(costs) - 1
        reconstructions.append(s_rec)

        print(
            f"Lambda: {lam:.3e}, "
            f"NRMSE: {errors[i]:.3e}, "
            f"Iterations: {iterations[i]}, "
            f"Time: {times[i]:.3f} s",
            flush=True
        )

        if iterations[i] == n_iter:
            print("Iteration limit reached")

    best_idx = np.argmin(errors)

    results[snr] = {
        "sigma": sigma,
        "errors": errors,
        "iterations": iterations,
        "times": times,
        "converged": iterations < n_iter,
        "initial_error": initial_error,
        "x0": x0,
        "best_lam": lams[best_idx],
        "best_error": errors[best_idx],
        "best_rec": reconstructions[best_idx]
    }

    if best_idx == 0 or best_idx == len(lams) - 1:
        print("Warning: best lambda is at the grid boundary")

# comparison table
print(f"\n{'SNR (dB)':>10} {'Sigma':>12} "
      f"{'Best lambda':>14} {'Best NRMSE':>12} "
      f"{'Zero-filled':>12} {'Converged':>10}")

for snr in snrs:
    r = results[snr]
    best_idx = np.argmin(r["errors"])

    print(
        f"{snr:>10} "
        f"{r['sigma']:>12.3e} "
        f"{r['best_lam']:>14.3e} "
        f"{r['best_error']:>12.3e} "
        f"{r['initial_error']:>12.3e} "
        f"{str(r['converged'][best_idx]):>10}"
    )

print(f"\nTotal runtime: {time.perf_counter() - t_total:.3f} s")

# output directory
Path("../report/figs").mkdir(parents=True, exist_ok=True)

# figure 1: lambda sweep
fig, ax = plt.subplots(figsize=(8, 5))

for snr in snrs:
    r = results[snr]
    converged = r["converged"]

    line, = ax.semilogx(
        lams, r["errors"], "-", label=f"{snr} dB"
    )

    ax.semilogx(
        lams[converged], r["errors"][converged],
        "o", color=line.get_color()
    )

    ax.semilogx(
        lams[~converged], r["errors"][~converged],
        "o", color=line.get_color(),
        markerfacecolor="none"
    )

# noiseless reference from 09
ax.semilogx(
    17.5, 0.040, "*", color="black",
    markersize=12, label="Noiseless optimum"
)

ax.set_xlabel(r"$\lambda$")
ax.set_ylabel("NRMSE")
ax.set_title("Effect of noise on 2D reconstruction")
ax.legend()
ax.grid(True)

fig.tight_layout()
fig.savefig("../report/figs/noise_2d_lambda.pdf")
plt.close(fig)

# figure 2: image comparison
fig, ax = plt.subplots(2, 3, figsize=(11, 8))

vmax = np.abs(S).max()

for i, snr in enumerate(snrs):
    r = results[snr]

    S0 = common.unvec(r["x0"], (ny, nx))
    S_rec = common.unvec(r["best_rec"], (ny, nx))
    error = common.unvec(
        np.abs(r["best_rec"] - s), (ny, nx)
    )

    ax[i, 0].imshow(
        np.abs(S0), cmap="gray", vmin=0, vmax=vmax
    )
    ax[i, 0].set_title(
        f"{snr} dB: Zero-filled\n"
        f"NRMSE = {r['initial_error']:.3e}"
    )

    ax[i, 1].imshow(
        np.abs(S_rec), cmap="gray", vmin=0, vmax=vmax
    )
    ax[i, 1].set_title(
        f"Reconstruction (lambda = {r['best_lam']:.2f})\n"
        f"NRMSE = {r['best_error']:.3e}"
    )

    ax[i, 2].imshow(
        error, cmap="gray", vmin=0, vmax=vmax
    )
    ax[i, 2].set_title("Absolute error")

    for axis in ax[i]:
        axis.axis("off")

fig.tight_layout()
fig.savefig("../report/figs/noise_2d_images.pdf")
plt.close(fig)

# save numerical results
Path("../report/data").mkdir(parents=True, exist_ok=True)

np.savez(
    "../report/data/noise_2d.npz",
    snrs=np.array(snrs),
    lams=lams,
    sigmas=np.array([results[d]["sigma"] for d in snrs]),
    errors=np.array([results[d]["errors"] for d in snrs]),
    iterations=np.array([results[d]["iterations"] for d in snrs]),
    times=np.array([results[d]["times"] for d in snrs]),
    converged=np.array([results[d]["converged"] for d in snrs]),
    best_lams=np.array([results[d]["best_lam"] for d in snrs]),
    best_errors=np.array([results[d]["best_error"] for d in snrs]),
    initial_errors=np.array([results[d]["initial_error"] for d in snrs]),
    best_recs=np.array([results[d]["best_rec"] for d in snrs]),
    x0s=np.array([results[d]["x0"] for d in snrs]),
    ground_truth=S,
    mask=mask,
    noise_base=noise_base,
    a=a,
    tol=tol,
    n_iter=n_iter
)