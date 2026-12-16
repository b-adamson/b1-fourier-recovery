import numpy as np
import matplotlib.pyplot as plt
import utils
from utils import ssim


data = np.load(utils.DATA / "sampling_patterns.npz")
names = data["names"]
S = data["ground_truth"]
best_recs = data["best_recs"]
errors = data["best_errors"]

# calculate SSIM for each pattern and seed
scores = np.zeros(errors.shape)

for p in range(len(names)):
    for seed in range(errors.shape[1]):
        scores[p, seed] = ssim(best_recs[p, seed], S)

# stats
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

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].bar(names, mean_nrmse, yerr=std_nrmse, capsize=4)
ax[0].set_ylabel("Mean NRMSE (lower is better)")
ax[1].bar(names, mean_ssim, yerr=std_ssim, capsize=4)
ax[1].set_ylabel("Mean SSIM (higher is better)")
ax[1].set_ylim(0, 1)

for axis in ax:
    axis.tick_params(axis="x", rotation=20)
    axis.grid(True, axis="y")

fig.tight_layout()

utils.FIGS.mkdir(parents=True, exist_ok=True)
fig.savefig(utils.FIGS / "ssim.pdf")
plt.close(fig)

np.savez(utils.DATA / "ssim.npz", names=names,
         nrmse=errors, ssim=scores)