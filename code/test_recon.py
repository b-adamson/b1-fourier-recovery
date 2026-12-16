"""Development tests for recon.py. Run:  python -m pytest test_recon.py -v

AI-assisted (declared). These check properties only (agreement with the FFT,
finite-difference gradients, monotone cost, recovery of the brief's spike
signal); they contain no implementation of your functions. They are a
development aid: the validation you present in the report must be your own.
"""
import numpy as np
import pytest

import common
import recon


def nrmse(recon, gt):
    return np.linalg.norm(recon - gt) / np.linalg.norm(gt)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.skip(f"{fn.__name__} not implemented yet")


RNG = np.random.default_rng(0)


def random_complex(n):
    return RNG.standard_normal(n) + 1j * RNG.standard_normal(n)


def half_random_rows(N, seed=1):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(N, N // 2, replace=False))


# ------------------------------------------------------------------ DFT
@pytest.mark.parametrize("N", [8, 64, 128])
def test_dft_matches_fft(N):
    F = call(recon.dft_matrix, N)
    assert F.shape == (N, N)
    s = random_complex(N)
    np.testing.assert_allclose(F @ s, common.fft1c(s), atol=1e-8 * N)


def test_dft_spikes_magnitude_and_phase():
    s = common.spike_signal()
    F = call(recon.dft_matrix, 128)
    Sf, ref = F @ s, common.fft1c(s)
    np.testing.assert_allclose(np.abs(Sf), np.abs(ref), atol=1e-8)
    # compare phase only where magnitude is non-negligible
    big = np.abs(ref) > 1e-6
    dphi = np.angle(Sf[big] / ref[big])
    assert np.max(np.abs(dphi)) < 1e-8


def test_dft_orthogonality():
    N = 64
    F = call(recon.dft_matrix, N)
    np.testing.assert_allclose(F.conj().T @ F, N * np.eye(N), atol=1e-8)


def test_dft_inverse_recovers_signal():
    F = call(recon.dft_matrix, 128)
    s = common.spike_signal()
    np.testing.assert_allclose(np.linalg.inv(F) @ (F @ s), s, atol=1e-10)


@pytest.mark.parametrize("shape", [(4, 6), (8, 8), (10, 12)])
def test_dft2_matches_fft2c(shape):
    F2 = call(recon.dft_matrix_2d, *shape)
    img = RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)
    np.testing.assert_allclose(F2 @ common.vec(img), common.vec(common.fft2c(img)),
                               atol=1e-8 * img.size)


# ------------------------------------------------------------------ cost / Huber
def test_cost_value():
    N = 32
    F = call(recon.dft_matrix, N)
    A, _ = common.matrix_op(F[half_random_rows(N)])
    s, y = random_complex(N), random_complex(N // 2)
    lam = 0.7
    expected = 0.5 * np.sum(np.abs(A(s) - y) ** 2) + lam * np.sum(np.abs(s))
    got = call(recon.cost, s, A, y, lam)
    assert np.isrealobj(got) or abs(np.imag(got)) < 1e-12
    assert np.isclose(np.real(got), expected)


def test_huber_shape():
    a = 0.1
    z = np.array([0, 0.05, -0.05j, 0.1, 0.3 + 0.4j, -2.0])
    h = call(recon.huber, z, a)
    r = np.abs(z)
    expected = np.where(r < a, r ** 2 / (2 * a), r - a / 2)
    np.testing.assert_allclose(np.real(h), expected, atol=1e-12)


def test_huber_continuous_at_a():
    a = 0.2
    eps = 1e-9
    h = call(recon.huber, np.array([a - eps, a + eps]), a)
    assert abs(h[0] - h[1]) < 1e-7


def _fd_complex_grad(f, s, h=1e-6):
    """Finite-difference df/dRe + i df/dIm for a real-valued f of complex s."""
    g = np.zeros_like(s, dtype=complex)
    for j in range(s.size):
        e = np.zeros_like(s, dtype=complex)
        e[j] = h
        dre = (f(s + e) - f(s - e)) / (2 * h)
        dim = (f(s + 1j * e) - f(s - 1j * e)) / (2 * h)
        g[j] = dre + 1j * dim
    return g


def test_huber_grad_finite_difference():
    a = 0.3
    s = np.array([0.05 + 0.1j, -0.2j, 0.5 - 0.4j, 2.0, -1 + 1j])
    g = call(recon.huber_grad, s, a)
    fd = _fd_complex_grad(lambda z: np.sum(np.real(recon.huber(z, a))), s)
    np.testing.assert_allclose(g, fd, atol=1e-5)


def test_cost_grad_finite_difference():
    N, lam, a = 16, 0.5, 0.05
    F = call(recon.dft_matrix, N)
    A, AH = common.matrix_op(F[half_random_rows(N)])
    s, y = random_complex(N), random_complex(N // 2)
    g = call(recon.cost_grad, s, A, AH, y, lam, a)

    def smooth_cost(z):
        return 0.5 * np.sum(np.abs(A(z) - y) ** 2) + lam * np.sum(np.real(recon.huber(z, a)))

    np.testing.assert_allclose(g, _fd_complex_grad(smooth_cost, s), rtol=1e-5, atol=1e-5)


# ------------------------------------------------------------------ optimisers
def _spike_problem():
    N = 128
    s = common.spike_signal(N)
    F = call(recon.dft_matrix, N)
    A, AH = common.matrix_op(F[half_random_rows(N)])
    return s, A, AH, A(s), N


def _check_solver(x, costs, s):
    costs = np.real(np.asarray(costs))
    assert np.all(np.isfinite(costs))
    assert costs[-1] < costs[0]
    # allow tiny numerical wiggles, but no real increases
    assert np.all(np.diff(costs) <= 1e-8 * costs[0] + 1e-12)
    assert nrmse(x, s) < 0.15


@pytest.mark.parametrize("lam", [0.5, 2.0])
def test_gradient_descent_recovers_spikes(lam):
    s, A, AH, y, N = _spike_problem()
    a = 1e-2
    step = 1.0 / (N + lam / a)         # 1 / Lipschitz constant
    x0 = AH(y) / N                      # zero-filled starting guess
    x, costs = call(recon.gradient_descent, A, AH, y, lam, x0, step, 3000, a)
    _check_solver(x, costs, s)


# ------------------------------------------------------------------ operators
@pytest.mark.parametrize("shape", [(6, 8), (8, 8)])
def test_fft_op_matches_matrix(shape):
    n = shape[0] * shape[1]
    rows = half_random_rows(n)
    mask = np.zeros(n, dtype=bool)
    mask[rows] = True
    A, AH = recon.fft_op(mask.reshape(shape))
    A_mat, AH_mat = common.matrix_op(recon.dft_matrix_2d(*shape)[rows])
    x, y = random_complex(n), random_complex(len(rows))
    np.testing.assert_allclose(A(x), A_mat(x), atol=1e-9)
    np.testing.assert_allclose(AH(y), AH_mat(y), atol=1e-9)


def test_tv_op_differences():
    img = np.arange(12).reshape(3, 4)
    Psi, _ = recon.tv_op(img.shape)
    expected = np.concatenate((
        (np.roll(img, -1, axis=1) - img).ravel(),
        (np.roll(img, -1, axis=0) - img).ravel()))
    np.testing.assert_array_equal(Psi(img.ravel()), expected)
    np.testing.assert_array_equal(Psi(np.ones(12)), np.zeros(24))


def test_tv_op_adjoint():
    Psi, PsiH = recon.tv_op((5, 7))
    x, d = random_complex(35), random_complex(70)
    assert np.isclose(np.vdot(Psi(x), d), np.vdot(x, PsiH(d)))


def test_tv_cost_grad_finite_difference():
    shape, lam, a = (4, 4), 0.5, 0.05
    A, AH = common.matrix_op(recon.dft_matrix_2d(*shape)[half_random_rows(16)])
    Psi, PsiH = recon.tv_op(shape)
    s, y = random_complex(16), random_complex(8)
    g = recon.cost_grad_tv(s, A, AH, y, lam, a, Psi, PsiH)

    def smooth_cost(z):
        return (0.5 * np.sum(np.abs(A(z) - y) ** 2)
                + lam * np.sum(recon.huber(Psi(z), a)))

    np.testing.assert_allclose(g, _fd_complex_grad(smooth_cost, s),
                               rtol=1e-5, atol=1e-5)


def test_gradient_descent_tv_decreases_cost():
    shape, lam, a = (6, 8), 0.5, 1e-2
    A, AH = common.matrix_op(recon.dft_matrix_2d(*shape)[half_random_rows(48)])
    Psi, PsiH = recon.tv_op(shape)
    y = A(random_complex(48))
    step = 1.0 / (48 + 8 * lam / a)
    s_rec, costs = recon.gradient_descent(
        A, AH, y, lam, AH(y) / 48, step, 200, a,
        Psi=Psi, PsiH=PsiH
    )
    assert costs[-1] < costs[0]
    assert np.all(np.diff(costs) <= 1e-8 * costs[0])
