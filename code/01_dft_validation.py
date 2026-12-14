"""Step 1: validate your DFT matrix (YOUR script: the brief says validation and
interpretation must be your own, so this one is left for you to write).

Suggested contents (brief, steps 1a-1d):
  - common.spike_signal() as the test vector
  - F = mine.dft_matrix(128); compare F @ s with common.fft1c(s)
    in magnitude AND phase, and report the max abs error
  - recover s with np.linalg.inv(F) and compare with the ground truth
  - save your figure(s) into ../report/figs/
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import common
import mine

N = 128
s = common.spike_signal()
F = mine.dft_matrix(N)
x = np.arange(-(N // 2), N // 2)
k = x / N

Sf = F @ s
ref = common.fft1c(s)

forward_error = np.abs(Sf - ref).max()
print(f"Maximum forward error: {forward_error:.2e}")

fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)

ax[0].plot(k, np.abs(Sf), label="DFT matrix")
ax[0].plot(k, np.abs(ref), "o", label="FFT")
ax[0].set_ylabel("|S_f|")
ax[0].legend()

ax[1].plot(k, np.angle(Sf), label="DFT matrix")
ax[1].plot(k, np.angle(ref), "o", label="FFT")
ax[1].set_ylabel("phase (rad)")
ax[1].set_xlabel("k")

fig.tight_layout()
plt.show()