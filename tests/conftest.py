"""Shared fixtures for the DSHpy test suite.

All test data are generated synthetically (in a pytest temporary folder),
so the suite does not depend on any experimental dataset.

The tests import the installed DSH package (`pip install -e ".[test]"` for
development; CI installs it without -e, to test the package as users get it).
"""
import os

import numpy as np
import pytest

from DSH import MIfile as MI

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_speckle(shape, speckle_px=3.0, rng=None):
    """Fully developed speckle pattern (exponential intensity statistics).

    A random complex Gaussian field is low-pass filtered with a circular pupil
    in Fourier space; the intensity |E|^2 has contrast ~1 and speckle size of
    roughly `speckle_px` pixels.
    """
    rng = np.random.default_rng() if rng is None else rng
    ny, nx = shape
    field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.fftfreq(nx)[None, :]
    pupil = (fx ** 2 + fy ** 2) <= (0.5 / speckle_px) ** 2
    E = np.fft.ifft2(np.fft.fft2(field) * pupil)
    I = np.abs(E) ** 2
    return I / I.mean()


@pytest.fixture
def rng():
    """Seeded random generator: tests are reproducible."""
    return np.random.default_rng(12345)


@pytest.fixture
def write_mifile(tmp_path):
    """Factory fixture: write a 3D array to an MIfile, return the opened MIfile object.

    Usage: mi = write_mifile(data, px_format='f', fps=10.0, name='foo')
    """
    created = []

    def _write(data, px_format='f', fps=1.0, px_size=1.0, name='test'):
        data = np.asarray(data)
        meta = {'hdr_len': 0, 'shape': list(data.shape), 'px_format': px_format,
                'fps': fps, 'px_size': px_size}
        fname = str(tmp_path / (name + '.dat'))
        MI.MIfile(fname, meta).WriteData(data)
        mi = MI.MIfile(fname, meta)
        created.append(mi)
        return mi

    yield _write
    for mi in created:
        mi.Close()


@pytest.fixture
def speckle_stack(rng):
    """Factory fixture returning a (n_img, ny, nx) stack of independent speckle images."""
    def _make(n_img=4, shape=(64, 80), speckle_px=3.0):
        return np.stack([make_speckle(shape, speckle_px, rng) for _ in range(n_img)])
    return _make


@pytest.fixture
def repo_test_data():
    """Folder with the small binary samples used by the tests (tests/data)."""
    return os.path.join(REPO_ROOT, 'tests', 'data')


@pytest.fixture
def model_corrmaps(tmp_path, write_mifile, speckle_stack):
    """Factory fixture: CorrMaps object whose correlation maps are replaced by given values.

    Usage: cm = model_corrmaps(corr_func, shape, lags=(1, 2, 4), fps=10.0, n_img=12, img_step=1, name='cmaps')
    Correlation maps are computed from speckle images (n_img images of the given shape, Gauss kernel with padding),
    with one frame every img_step images. Then the map of every lag (in images) is replaced by corr_func(lag):
    an array that broadcasts to [frame, row, column] (e.g. a model of the displacement rate * lag / fps).
    The map of lag 0 (d0) is the one computed from the images.
    """
    from DSH import CorrMaps as CM
    from DSH import Kernel as K

    def _make(corr_func, shape, lags=(1, 2, 4), fps=10.0, n_img=12, img_step=1, name='cmaps'):
        mi = write_mifile(speckle_stack(n_img=n_img, shape=shape).astype(np.float32), fps=fps, name=name + '_images')
        kernel = K.Kernel()
        kernel.Initialize((7, 7), 'Gauss', {'sigma': (2.0, 2.0)}, padding=True)
        out = str(tmp_path / name)
        cm = CM.CorrMaps(mi, out, lagList=list(lags), convKernel=kernel, imgRange=[0, n_img, img_step])
        cm.Compute()
        n_maps = len(range(0, n_img, img_step))
        for lag in lags:
            np.broadcast_to(corr_func(lag), (n_maps,) + tuple(shape)).astype(np.float32).tofile(
                os.path.join(out, 'CorrMap_d{0:04d}.dat'.format(lag)))
        return cm
    return _make
