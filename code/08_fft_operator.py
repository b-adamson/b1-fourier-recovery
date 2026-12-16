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


# load and flatten angiogram
S = common.load_angio(factor=2)
ny, nx = S.shape
n = ny * nx
s = common.vec(S)

# random sampling mask
rows = np.sort(rng.choice(n, n // 2, replace=False))
mask = np.zeros(n, dtype=bool)
mask[rows] = True
mask = mask.reshape(ny, nx)

F2 = recon.dft_matrix_2d(ny, nx)
A_mat, AH_mat = common.matrix_op(F2[rows])
A_fft, AH_fft = recon.fft_op(mask)

# random complex vectors to validate
v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
w = (rng.standard_normal(len(rows))
     + 1j * rng.standard_normal(len(rows)))

forward_error = np.abs(A_mat(v) - A_fft(v)).max()
adjoint_error = np.abs(AH_mat(w) - AH_fft(w)).max()

print(f"Forward error: {forward_error:.3e}")
print(f"Adjoint error: {adjoint_error:.3e}")

# timing comparison
n_calls = 100

t0 = time.perf_counter()
for _ in range(n_calls):
    AH_mat(A_mat(v))
t_mat = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(n_calls):
    AH_fft(A_fft(v))
t_fft = time.perf_counter() - t0

print(f"\nMatrix operator time: {t_mat:.6f} s")
print(f"FFT operator time: {t_fft:.6f} s")
print(f"Operator speed-up: {t_mat / t_fft:.2f}x")

# optimisation params
lam = 1.0
a = 1e-3
tol = 1e-12
step = 1 / (n + lam / a)
n_iter = 200_000

# identical measurements and starting guess
y = A_mat(s)
x0 = AH_mat(y) / n

# matrix reconstruction
print("\nRunning matrix reconstruction", flush=True)

t0 = time.perf_counter()
s_mat, costs_mat = recon.gradient_descent(
    A_mat, AH_mat, y, lam, x0, step, n_iter, a, tol=tol
)
time_mat = time.perf_counter() - t0

# FFT reconstruction
print("Running FFT reconstruction", flush=True)

t0 = time.perf_counter()
s_fft, costs_fft = recon.gradient_descent(
    A_fft, AH_fft, y, lam, x0, step, n_iter, a, tol=tol
)
time_fft = time.perf_counter() - t0

# comparison
print("\nMatrix reconstruction:")
print(f"NRMSE: {nrmse(s_mat, s):.3e}")
print(f"Iterations: {len(costs_mat) - 1}")
print(f"Time: {time_mat:.3f} s")

print("\nFFT reconstruction:")
print(f"NRMSE: {nrmse(s_fft, s):.3e}")
print(f"Iterations: {len(costs_fft) - 1}")
print(f"Time: {time_fft:.3f} s")

print(f"\nReconstruction speed-up: {time_mat / time_fft:.2f}x")
print(f"Maximum reconstruction difference: "
      f"{np.abs(s_mat - s_fft).max():.3e}")

S_mat = common.unvec(s_mat, (ny, nx))
S_fft = common.unvec(s_fft, (ny, nx))
max_difference = np.abs(S_mat - S_fft).max()




fig, ax = plt.subplots(1, 3, figsize=(10.5, 4))

vmax = np.abs(S).max()

ax[0].imshow(np.abs(S), cmap="gray", vmin=0, vmax=vmax)
ax[0].set_title("Ground truth")
ax[1].imshow(np.abs(S_mat), cmap="gray", vmin=0, vmax=vmax)
ax[1].set_title(f"Matrix\nNRMSE = ${utils.sig(nrmse(s_mat, s))}$")
ax[2].imshow(np.abs(S_fft), cmap="gray", vmin=0, vmax=vmax)
ax[2].set_title(
    f"FFT\nNRMSE = ${utils.sig(nrmse(s_fft, s))}$\n"
    f"max difference from matrix = ${utils.sig(max_difference, 2)}$"
)

for axis in ax:
    axis.axis("off")

fig.tight_layout()

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/fft_operator.pdf")

plt.close(fig)