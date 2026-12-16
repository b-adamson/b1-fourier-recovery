"""DFT matrices, cost function, Huber smoothing and optimisers for
undersampled Fourier signal recovery.

Tests: python -m pytest test_recon.py -v

Conventions (see common.py):
  - centric ordering, k = 0 in the middle, unnormalised forward DFT
  - x = -(N/2):(N/2-1),  k = (-(N/2):(N/2-1))/N   (brief, step 1b)
  - 2D images are flattened with common.vec (row-major), so element (iy, ix)
    of an (ny, nx) image sits at index iy * nx + ix.
  - solvers take the forward operator A and its adjoint AH as callables:
    common.matrix_op(Fu) gives these for an explicit matrix. (A matrix-free FFT
    version with the same interface is one of the extensions: yours to write.)
"""
import numpy as np
import common


# ---------------------------------------------------------------- step 1
def dft_matrix(N):
    """N x N complex matrix F with F @ s == common.fft1c(s)."""
    x = np.arange(-(N // 2), N // 2)
    k = x / N
    table = np.outer(k, x)
    return np.exp(-2j * np.pi * table)


def dft_matrix_2d(ny, nx):
    """(ny*nx) x (ny*nx) matrix F2 with
    F2 @ common.vec(img) == common.vec(common.fft2c(img))."""
    return np.kron(dft_matrix(ny), dft_matrix(nx)) # kronecker identity 


# ---------------------------------------------------------------- step 3
def cost(s, A, y, lam):
    """C(s) = 0.5 * ||A(s) - y||_2^2 + lam * ||s||_1   (exact L1, real scalar)."""
    residual = A(s) - y
    data_consistency = 0.5 * np.sum(np.abs(residual)**2)
    sparsity = lam * np.sum(np.abs(s))
    return data_consistency + sparsity


def huber(s, a):
    """Elementwise Huber function h(s_j) for complex s (array, same shape)."""
    r = np.abs(s)
    return np.where(r < a, r**2 / (2 * a), r - a / 2)


def huber_grad(s, a):
    """Elementwise [grad h(s)]_j for complex s (array, same shape)."""
    r = np.abs(s)
    return s / np.maximum(r, a) # avoids div by 0 error


def cost_grad(s, A, AH, y, lam, a):
    """Complex gradient  AH(A(s) - y) + lam * huber_grad(s, a)."""
    return AH(A(s) - y) + lam * huber_grad(s, a)


# ---------------------------------------------------------------- step 3d
def gradient_descent(A, AH, y, lam, x0, step, n_iter, a, tol=None):
    """Minimise the Huber-smoothed cost.

    Returns (x, costs) where costs[i] = cost(x_i, A, y, lam)
    for each iterate. Optional tol enables early stopping.
    """
    x = x0.copy() # prevents overwrite
    costs = [cost(x, A, y, lam)]

    for _ in range(n_iter):
        grad = cost_grad(x, A, AH, y, lam, a)
        x = x - step * grad
        costs.append(cost(x, A, y, lam))

        if tol:
            rel_change = abs(costs[-1] - costs[-2]) / max(abs(costs[-2]), 1e-16)
            if rel_change < tol:
                break

    return x, np.array(costs)


def fft_op(mask):
    ny, nx = mask.shape
    n = ny * nx
    sampled = common.vec(mask)

    def A(x):
        X = common.unvec(x, (ny, nx))
        Xf = common.fft2c(X)
        return common.vec(Xf)[sampled]

    def AH(y):
        Xf = np.zeros(n, dtype=complex)
        Xf[sampled] = y
        X = common.ifft2c(common.unvec(Xf, (ny, nx)))
        return n * common.vec(X)

    return A, AH


def tv_op(shape):
    n = np.prod(shape)

    def Psi(x):
        img = x.reshape(shape)
        dx = np.roll(img, -1, axis=1) - img
        dy = np.roll(img, -1, axis=0) - img
        return np.concatenate((dx.ravel(), dy.ravel()))

    def PsiH(d):
        dx = d[:n].reshape(shape)
        dy = d[n:].reshape(shape)

        hx = np.roll(dx, 1, axis=1) - dx
        hy = np.roll(dy, 1, axis=0) - dy

        return (hx + hy).ravel()

    return Psi, PsiH


def cost_tv(s, A, y, lam, Psi):
    residual = A(s) - y
    return (0.5 * np.sum(np.abs(residual)**2)
            + lam * np.sum(np.abs(Psi(s))))


def cost_grad_tv(s, A, AH, y, lam, a, Psi, PsiH):
    return AH(A(s) - y) + lam * PsiH(huber_grad(Psi(s), a))


def gradient_descent_tv(A, AH, y, lam, x0, step,
                        n_iter, a, Psi, PsiH, tol=None):
    x = x0.copy()
    costs = [cost_tv(x, A, y, lam, Psi)]

    for _ in range(n_iter):
        grad = cost_grad_tv(x, A, AH, y, lam, a, Psi, PsiH)
        x = x - step * grad
        costs.append(cost_tv(x, A, y, lam, Psi))

        if tol:
            rel_change = abs(costs[-1] - costs[-2]) / max(
                abs(costs[-2]), 1e-16
            )
            if rel_change < tol:
                break

    return x, np.array(costs)


# ---------------------------------------------------------------- optional
def ista(A, AH, y, lam, x0, step, n_iter, fast=False):
    """Optional: proximal gradient (ISTA; FISTA if fast=True). Same return
    convention as gradient_descent. Leave as NotImplementedError to skip."""
    raise NotImplementedError
