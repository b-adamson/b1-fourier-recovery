"""Shared metrics, k-space sampling patterns, output paths and figure style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity


# output folders, independent of the directory a script is run from
REPORT = Path(__file__).resolve().parent.parent / "report"
FIGS = REPORT / "figs"
DATA = REPORT / "data"

# applies to every figure in any script that imports this module
plt.rcParams["savefig.bbox"] = "tight"


def sig(v, n=3):
    """n significant figures, for use inside $...$ in figure labels."""
    text = f"{v:#.{n}g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        return rf"{mantissa}\times10^{{{int(exponent)}}}"
    return text.rstrip(".")


def nrmse(s_rec, s):
    return np.linalg.norm(s_rec - s) / np.linalg.norm(s)


def ssim(s_rec, S):
    return structural_similarity(
        np.abs(s_rec).reshape(S.shape),
        np.abs(S), data_range=np.abs(S).max()
    )


def uniform_mask(ny, nx, m, rng):
    mask = np.zeros(ny * nx, dtype=bool)
    mask[rng.choice(ny * nx, m, replace=False)] = True
    return mask.reshape(ny, nx)


def central_mask(ny, nx, m, rng):
    mask = np.zeros((ny, nx), dtype=bool)
    cy, cx = ny // 2, nx // 2
    mask[cy-10:cy+10, cx-10:cx+10] = True

    flat = mask.ravel()
    flat[rng.choice(np.flatnonzero(~flat),
                    m - flat.sum(), replace=False)] = True
    return mask


def variable_density_mask(ny, nx, m, rng):
    Y, X = np.meshgrid(np.arange(ny) - ny // 2,
                       np.arange(nx) - nx // 2, indexing="ij")
    p = (np.exp(-(X**2 + Y**2) / (2 * 15**2)) + 0.05).ravel()

    mask = np.zeros(ny * nx, dtype=bool)
    mask[rng.choice(ny * nx, m, replace=False, p=p/p.sum())] = True
    return mask.reshape(ny, nx)


def line_mask(ny, nx, m, rng):
    ky = np.arange(ny) - ny // 2
    p = np.exp(-ky**2 / (2 * 15**2)) + 0.05

    mask = np.zeros((ny, nx), dtype=bool)
    mask[rng.choice(ny, m // nx, replace=False, p=p/p.sum()), :] = True
    return mask
