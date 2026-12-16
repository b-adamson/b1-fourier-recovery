import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
import common
import recon
import utils

rng = np.random.default_rng(0)


def nrmse(s_rec, s):
    return np.linalg.norm(s_rec - s) / np.linalg.norm(s)


# angiogram
S = common.load_angio(factor=2)
ny, nx = S.shape
n = ny * nx
s = common.vec(S)
F2 = recon.dft_matrix_2d(ny, nx)

print("Image shape:", S.shape)
print("Number of pixels:", n)
print("DFT matrix shape:", F2.shape)
print(f"DFT matrix memory: {F2.nbytes / 1e6:.2f} MB")

# random undersampling
Fu = F2[np.sort(rng.choice(n, n // 2, replace=False))]
A, AH = common.matrix_op(Fu)
y = A(s)

# optimisation params
x0 = AH(y) / n
lam = 1.0
a = 1e-3
tol = 1e-12
step = 1 / (n + lam / a)
n_iter = 200_000

# grad descent
print("Running gradient descent")
t0 = time.perf_counter()
s_rec, costs = recon.gradient_descent(
    A, AH, y, lam, x0, step, n_iter, a, tol=tol
)
elapsed = time.perf_counter() - t0

# reconstruction errors
initial_error = nrmse(x0, s)
final_error = nrmse(s_rec, s)

print(f"Lambda: {lam}")
print(f"Initial NRMSE: {initial_error:.3e}")
print(f"Reconstructed NRMSE: {final_error:.3e}")
print(f"Iterations: {len(costs) - 1}")
print(f"Time: {elapsed:.3f} s")

# reshape vectors into images
S0 = common.unvec(x0, (ny, nx))
S_rec = common.unvec(s_rec, (ny, nx))
error = common.unvec(np.abs(s_rec - s), (ny, nx))



fig, ax = plt.subplots(1, 4, figsize=(14, 4))

vmax = np.abs(S).max()

ax[0].imshow(np.abs(S), cmap="gray", vmin=0, vmax=vmax)
ax[0].set_title("Ground truth")
ax[1].imshow(np.abs(S0), cmap="gray", vmin=0, vmax=vmax)
ax[1].set_title(f"Zero-filled\nNRMSE = ${utils.sig(initial_error)}$")
ax[2].imshow(np.abs(S_rec), cmap="gray", vmin=0, vmax=vmax)
ax[2].set_title(f"Reconstruction\nNRMSE = ${utils.sig(final_error)}$")
ax[3].imshow(error, cmap="gray", vmin=0, vmax=vmax)
ax[3].set_title("Absolute error")

for axis in ax:
    axis.axis("off")

fig.tight_layout()

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/angio_2d.pdf")

plt.close(fig)