"""Minimal shared helpers (AI-assisted, declared in AI_PROMPTS.md).

Everything here is either given in the project brief or is plain reshaping:
  - fft1c (brief, step 1c) and the matching 2D / inverse versions,
    used only to CHECK your own DFT matrix
  - the brief's 1D test signal (step 1a) and angio.mat loading (step 5c)
  - vec/unvec reshaping, and a wrapper turning a matrix into (A, AH) callables
"""
import os

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))


def fft1c(x):
    return np.fft.ifftshift(np.fft.fft(np.fft.fftshift(x)))


def ifft1c(X):
    return np.fft.ifftshift(np.fft.ifft(np.fft.fftshift(X)))


def fft2c(x):
    return np.fft.ifftshift(np.fft.fft2(np.fft.fftshift(x)))


def ifft2c(X):
    return np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(X)))


def spike_signal(N=128):
    """The brief's 1D test vector (MATLAB 1-based indices -> 0-based)."""
    s = np.zeros(N, dtype=complex)
    s[39], s[59], s[79], s[87] = 3, 5, 10, 0.5
    return s


def load_angio(path=None, factor=1):
    """Load the 90x90 angiogram. factor=2 keeps every other pixel and crops
    to an even size (44x44), since the centric convention assumes even N."""
    path = path or os.path.join(HERE, "angio.mat")
    S = sio.loadmat(path)["S"].astype(complex)[::factor, ::factor]
    ny, nx = S.shape
    return S[: ny - ny % 2, : nx - nx % 2]


def vec(img):
    """2D image -> 1D vector, row-major: pixel (iy, ix) -> iy * nx + ix."""
    return np.asarray(img).reshape(-1)


def unvec(v, shape):
    return np.asarray(v).reshape(shape)


def matrix_op(M):
    """Wrap a matrix as (A, AH) callables: A(x) = M x, AH(y) = M^H y."""
    MH = M.conj().T
    return (lambda x: M @ x), (lambda y: MH @ y)
