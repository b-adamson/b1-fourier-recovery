import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import common
import recon

rng = np.random.default_rng(0)

N = 128
s = common.spike_signal()
F = recon.dft_matrix(N)
x = np.arange(-N // 2, N // 2)

Fu_reg = F[np.arange(0, N, 2)]
Fu_rand = F[np.sort(rng.choice(N, N // 2, replace=False))]

sf_reg = Fu_reg @ s
s_rec_reg = np.linalg.pinv(Fu_reg) @ sf_reg
sf_rand = Fu_rand @ s
s_rec_rand = np.linalg.pinv(Fu_rand) @ sf_rand

fig, ax = plt.subplots(2, 1, figsize=(10, 6))

ax[0].plot(x, np.abs(s_rec_reg), label="Reconstruction")
ax[0].plot(x, np.abs(s), "--", label="True signal")
ax[0].set_title("Regular undersampling")
ax[0].set_ylabel("Signal amplitude")
ax[0].legend()

ax[1].plot(x, np.abs(s_rec_rand), label="Reconstruction")
ax[1].plot(x, np.abs(s), "--", label="True signal")
ax[1].set_title("Random undersampling")
ax[1].set_ylabel("Signal amplitude")
ax[1].set_xlabel("x")
ax[1].legend()

fig.tight_layout()

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/undersampling.pdf")

plt.show()