"""Checks on common.py."""
import numpy as np

import common

rng = np.random.default_rng(0)


def test_fft_roundtrip():
    x = rng.standard_normal(64) + 1j * rng.standard_normal(64)
    np.testing.assert_allclose(common.ifft1c(common.fft1c(x)), x, atol=1e-12)
    img = rng.standard_normal((8, 10))
    np.testing.assert_allclose(common.ifft2c(common.fft2c(img)), img, atol=1e-12)


def test_vec_roundtrip():
    img = np.arange(12).reshape(3, 4)
    assert np.array_equal(common.unvec(common.vec(img), img.shape), img)
    assert common.vec(img)[1 * 4 + 2] == img[1, 2]


def test_matrix_op_adjoint():
    M = rng.standard_normal((5, 8)) + 1j * rng.standard_normal((5, 8))
    A, AH = common.matrix_op(M)
    x = rng.standard_normal(8) + 1j * rng.standard_normal(8)
    y = rng.standard_normal(5) + 1j * rng.standard_normal(5)
    assert np.isclose(np.vdot(A(x), y), np.vdot(x, AH(y)))


def test_angio_loads():
    assert common.load_angio().shape == (90, 90)
    assert common.load_angio(factor=2).shape == (44, 44)
