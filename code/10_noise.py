import numpy as np
import matplotlib.pyplot as plt
import time
import common
import recon
import utils
from utils import nrmse

rng = np.random.default_rng(0)
noise_rng = np.random.default_rng(42)


# 1D spike signal
N = 128
s = common.spike_signal()
F = recon.dft_matrix(N)

# random 50% sampling
rows = np.sort(rng.choice(N, N // 2, replace=False))
Fu = F[rows]

A, AH = common.matrix_op(Fu)
y = A(s)
m = len(y)

# optimisation params
a = 1e-3
tol = 1e-10
n_iter = 200_000
lams = np.logspace(-2, 2, 12)

# noise params
snrs = [np.inf, 40, 30, 20, 10]
rms_y = np.sqrt(np.mean(np.abs(y)**2))

# same noise realisation scaled for each SNR
noise_base = (
    noise_rng.standard_normal(m)
    + 1j * noise_rng.standard_normal(m)
) / np.sqrt(2)

results = {}
t_total = time.perf_counter()

for snr in snrs:

    sigma = rms_y / 10**(snr / 20)
    noise = sigma * noise_base
    y_noisy = y + noise

    # 0-filled reconstruction from noisy measurements
    x0 = AH(y_noisy) / N
    initial_error = nrmse(x0, s)

    errors = np.zeros(len(lams))
    iterations = np.zeros(len(lams), dtype=int)

    print(f"\nRunning SNR = {snr} dB")
    print(f"Sigma: {sigma:.3e}")
    print(f"Zero-filled NRMSE: {initial_error:.3e}")

    # lambda sweep
    for i, lam in enumerate(lams):
        step = 1 / (N + lam / a)

        s_rec, costs = recon.gradient_descent(
            A, AH, y_noisy, lam, x0, step, n_iter, a, tol=tol
        )

        errors[i] = nrmse(s_rec, s)
        iterations[i] = len(costs) - 1

        print(
            f"Lambda: {lam:.3e}, "
            f"NRMSE: {errors[i]:.3e}, "
            f"Iterations: {iterations[i]}",
            flush=True
        )

        if iterations[i] == n_iter:
            print("Iteration limit reached")

    best_idx = np.argmin(errors)

    results[snr] = {
        "sigma": sigma,
        "errors": errors,
        "iterations": iterations,
        "initial_error": initial_error,
        "best_lam": lams[best_idx],
        "best_error": errors[best_idx],
        "converged": iterations[best_idx] < n_iter
    }

# comparison table
print(f"\n{'SNR (dB)':>10} {'Sigma':>12} "
      f"{'Best lambda':>14} {'Best NRMSE':>12} "
      f"{'Zero-filled':>12} {'Converged':>10}")

for snr in snrs:
    r = results[snr]

    print(
        f"{snr:>10.0f} "
        f"{r['sigma']:>12.3e} "
        f"{r['best_lam']:>14.3e} "
        f"{r['best_error']:>12.3e} "
        f"{r['initial_error']:>12.3e} "
        f"{str(r['converged']):>10}"
    )

print(f"\nTotal runtime: {time.perf_counter() - t_total:.3f} s")

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# NRMSE against lambda
for snr in snrs:
    r = results[snr]

    label = "Noiseless" if np.isinf(snr) else f"{snr} dB"

    line, = ax[0].loglog(lams, r["errors"], "-", label=label)

    converged = r["iterations"] < n_iter

    ax[0].loglog( lams[converged], r["errors"][converged], "o", color=line.get_color())
    ax[0].loglog(
        lams[~converged], r["errors"][~converged],
        "o", color=line.get_color(),
        markerfacecolor="none"
    )

ax[0].set_xlabel(r"$\lambda$")
ax[0].set_ylabel("NRMSE")
ax[0].legend()
ax[0].grid(True)

# best lambda against noise level
noisy_snrs = [snr for snr in snrs if not np.isinf(snr)]
sigmas = np.array([results[snr]["sigma"] for snr in noisy_snrs])
best_lams = np.array([results[snr]["best_lam"] for snr in noisy_snrs])
ax[1].loglog(sigmas, best_lams, "o-", label="Best lambda")

# proportional ref line
ref = best_lams[0] * sigmas / sigmas[0]

ax[1].loglog(sigmas, ref, "--", label=r"$\lambda \propto \sigma$")
ax[1].set_xlabel(r"Noise standard deviation $\sigma$")
ax[1].set_ylabel(r"Best $\lambda$")
ax[1].legend()
ax[1].grid(True)

fig.tight_layout()

utils.FIGS.mkdir(parents=True, exist_ok=True)
fig.savefig(utils.FIGS / "noise.pdf")

plt.close(fig)

# save numerical results
utils.DATA.mkdir(parents=True, exist_ok=True)
np.savez(utils.DATA / "noise.npz",
         snrs=snrs, lams=lams,
         sigmas=[results[d]["sigma"] for d in snrs],
         errors=[results[d]["errors"] for d in snrs],
         iterations=[results[d]["iterations"] for d in snrs],
         best_lams=[results[d]["best_lam"] for d in snrs],
         best_errors=[results[d]["best_error"] for d in snrs],
         initial_errors=[results[d]["initial_error"] for d in snrs],
         a=a, tol=tol, n_iter=n_iter)
