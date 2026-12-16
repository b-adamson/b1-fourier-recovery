import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter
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


# ------------------------------------------------ validation

rng = np.random.default_rng(42)

shape = (4, 6)
n = np.prod(shape)
Psi, PsiH = recon.tv_op(shape)

x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
d = rng.standard_normal(2*n) + 1j * rng.standard_normal(2*n)

# adjoint test
lhs = np.vdot(Psi(x), d)
rhs = np.vdot(x, PsiH(d))

adjoint_error = abs(lhs - rhs)
print(f"TV adjoint error: {adjoint_error:.3e}")

assert np.allclose(lhs, rhs)

# finite-difference grad test
F = recon.dft_matrix_2d(*shape)
rows = rng.choice(n, n // 2, replace=False)
A, AH = common.matrix_op(F[rows])

y = A(x)
lam = 1.0
a = 1e-3

z = rng.standard_normal(n) + 1j * rng.standard_normal(n)
v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
v /= np.linalg.norm(v)


def smooth_cost(z):
    return (0.5 * np.sum(np.abs(A(z) - y)**2)
            + lam * np.sum(recon.huber(Psi(z), a)))


eps = 1e-6

numerical = (smooth_cost(z + eps*v)
             - smooth_cost(z - eps*v)) / (2*eps)

grad = recon.cost_grad_tv(z, A, AH, y, lam, a, Psi, PsiH)
analytical = np.real(np.vdot(grad, v))

print(f"Numerical gradient: {numerical:.8e}")
print(f"Analytical gradient: {analytical:.8e}")
print(f"Gradient error: {abs(numerical-analytical):.3e}")

# ------------------------------------------------ experiment

S = common.load_angio()
ny, nx = S.shape
n = ny * nx

images = {
    "Angiogram": S,
    "Blurred angiogram": gaussian_filter(S, sigma=2)
}

# central-square mask, 1/3 sampling
rng = np.random.default_rng(0)

mask = np.zeros((ny, nx), dtype=bool)
cy, cx = ny // 2, nx // 2
mask[cy-10:cy+10, cx-10:cx+10] = True

flat = mask.ravel()
m = n // 3
flat[rng.choice(np.flatnonzero(~flat),
                m - flat.sum(), replace=False)] = True

assert mask.sum() == m

A, AH = recon.fft_op(mask)
Psi, PsiH = recon.tv_op(S.shape)

# optimisation params
a = 1e-3
tol = 1e-10
n_iter = 100_000

lams = np.logspace(-0.5, 2, 6)

results = {}
t_total = time.perf_counter()

for name, img in images.items():
    s = common.vec(img)
    y = A(s)
    x0 = AH(y) / n

    for method in ["L1", "TV"]:
        errors = []
        scores = []
        iterations = []
        recs = []

        for lam in lams:
            t0 = time.perf_counter()

            if method == "L1":
                step = 1 / (n + lam / a)

                s_rec, costs = recon.gradient_descent(
                    A, AH, y, lam, x0, step,
                    n_iter, a, tol=tol
                )
            else:
                step = 1 / (n + 8*lam / a)

                s_rec, costs = recon.gradient_descent_tv(
                    A, AH, y, lam, x0, step,
                    n_iter, a, Psi, PsiH, tol=tol
                )

            errors.append(nrmse(s_rec, s))
            scores.append(ssim(s_rec, img))
            iterations.append(len(costs) - 1)
            recs.append(s_rec)

            print(f"{name}, {method}, lambda={lam:.3e}, "
                  f"NRMSE={errors[-1]:.3e}, "
                  f"SSIM={scores[-1]:.4f}, "
                  f"iterations={iterations[-1]}, "
                  f"time={time.perf_counter()-t0:.2f}s",
                  flush=True)

            if iterations[-1] == n_iter:
                print("Iteration limit reached")

        conv = np.array(iterations) < n_iter
        i = np.nanargmin(np.where(conv, errors, np.nan))

        results[name, method] = {
            "rec": recs[i],
            "lam": lams[i],
            "nrmse": errors[i],
            "ssim": scores[i],
            "iterations": iterations[i],
            "errors": errors,
            "scores": scores
        }

        if i in (0, len(lams)-1):
            print("Warning: optimum at lambda grid boundary")

# comparison table
print(f"\n{'Image':<22} {'Method':<6} {'Lambda':>10} "
      f"{'NRMSE':>12} {'SSIM':>10}")

for (name, method), r in results.items():
    print(f"{name:<22} {method:<6} {r['lam']:>10.3e} "
          f"{r['nrmse']:>12.3e} {r['ssim']:>10.4f}")

    if r["iterations"] == n_iter:
        print("Warning: selected run reached iteration limit")

print(f"\nTotal runtime: {time.perf_counter()-t_total:.2f}s")

# ------------------------------------------------ figures from here on

fig, ax = plt.subplots(2, 3, figsize=(11, 8), constrained_layout=True)

vmax = np.abs(S).max()

for i, (name, img) in enumerate(images.items()):
    ax[i, 0].imshow(np.abs(img), cmap="gray", vmin=0, vmax=vmax)
    ax[i, 0].set_title(name)

    for j, method in enumerate(["L1", "TV"], start=1):
        r = results[name, method]
        rec = np.abs(r["rec"]).reshape(img.shape)

        ax[i, j].imshow(rec, cmap="gray", vmin=0, vmax=vmax)
        ax[i, j].set_title(
            rf"{method}, $\lambda = {utils.sig(r['lam'])}$" "\n"
            f"NRMSE = ${utils.sig(r['nrmse'])}$, "
            f"SSIM = ${utils.sig(r['ssim'])}$"
        )

    for axis in ax[i]:
        axis.axis("off")

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/total_variation.pdf")
plt.close(fig)

Path("../report/data").mkdir(parents=True, exist_ok=True)
np.savez("../report/data/total_variation.npz",
         names=list(images),
         methods=["L1", "TV"],
         lams=lams,
         errors=[r["errors"] for r in results.values()],
         scores=[r["scores"] for r in results.values()],
         best_recs=[r["rec"] for r in results.values()],
         best_lams=[r["lam"] for r in results.values()],
         ground_truths=list(images.values()),
         mask=mask)