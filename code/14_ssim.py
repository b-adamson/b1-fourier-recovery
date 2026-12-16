import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import structural_similarity


def ssim(s_rec, S):
    img = np.abs(s_rec).reshape(S.shape)
    truth = np.abs(S)
    return structural_similarity(
        img, truth, data_range=truth.max()
    )


# load saved sampling experiments
data = np.load("../report/data/sampling_patterns.npz")

names = data["names"]
S = data["ground_truth"]
best_recs = data["best_recs"]
errors = data["best_errors"]

# calculate SSIM for each pattern and seed
scores = np.zeros(errors.shape)

for p in range(len(names)):
    for seed in range(errors.shape[1]):
        scores[p, seed] = ssim(best_recs[p, seed], S)

# statistics
mean_nrmse = errors.mean(axis=1)
std_nrmse = errors.std(axis=1)

mean_ssim = scores.mean(axis=1)
std_ssim = scores.std(axis=1)

# comparison table
print(f"{'Pattern':<25} {'NRMSE':>12} {'SSIM':>12}")

for p, name in enumerate(names):
    print(f"{name:<25} {mean_nrmse[p]:>12.3e} "
          f"{mean_ssim[p]:>12.6f}")

print("\nNRMSE ranking:", names[np.argsort(mean_nrmse)])
print("SSIM ranking:", names[np.argsort(-mean_ssim)])

# plots
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

ax[0].bar(names, mean_nrmse, yerr=std_nrmse, capsize=4)
ax[0].set_ylabel("Mean NRMSE")
ax[0].set_title("NRMSE (lower is better)")

ax[1].bar(names, mean_ssim, yerr=std_ssim, capsize=4)
ax[1].set_ylabel("Mean SSIM")
ax[1].set_title("SSIM (higher is better)")
ax[1].set_ylim(0, 1)

for axis in ax:
    axis.tick_params(axis="x", rotation=20)
    axis.grid(True, axis="y")

fig.tight_layout()

Path("../report/figs").mkdir(parents=True, exist_ok=True)
fig.savefig("../report/figs/ssim.pdf")
plt.close(fig)

np.savez("../report/data/ssim.npz", names=names,
         nrmse=errors, ssim=scores)