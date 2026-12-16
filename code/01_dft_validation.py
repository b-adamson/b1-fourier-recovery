"""Step 1: validate your DFT matrix (YOUR script: the brief says validation and
interpretation must be your own, so this one is left for you to write).

Suggested contents (brief, steps 1a-1d):
  - common.spike_signal() as the test vector
  - F = recon.dft_matrix(128); compare F @ s with common.fft1c(s)
    in magnitude AND phase, and report the max abs error
  - recover s with np.linalg.inv(F) and compare with the ground truth
  - save your figure(s) into ../report/figs/
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import common
import recon
import utils

N = 128
s = common.spike_signal()
F = recon.dft_matrix(N)
x = np.arange(-(N // 2), N // 2)
k = x / N

Sf = F @ s
ref = common.fft1c(s)
s_rec = np.linalg.inv(F) @ Sf

forward_error = np.abs(Sf - ref).max()
print(f"Maximum forward error: {forward_error:.2e}")

inverse_error = np.abs(s_rec - s).max()
print(f"Maximum inverse error: {inverse_error:.2e}")

fig, ax = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)

ax[0].plot(k, np.abs(Sf), label="DFT matrix")
ax[0].plot(k, np.abs(ref), "o", label="FFT")
ax[0].set_ylabel(r"$|S_f|$")
ax[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

ax[1].plot(k, np.angle(Sf), label="DFT matrix")
ax[1].plot(k, np.angle(ref), "o", label="FFT")
ax[1].set_ylabel("phase (rad)")
ax[1].set_xlabel("k")

ax[2].plot(x, np.abs(s_rec), label="Recovered signal")
ax[2].plot(x, np.abs(s), "o", label="Original signal")
ax[2].set_xlabel("x")
ax[2].set_ylabel("Signal amplitude")
ax[2].legend(loc="upper left")

figs = Path("../report/figs")
figs.mkdir(parents=True, exist_ok=True)
fig.savefig(figs / "dft_validation.pdf")

plt.show()