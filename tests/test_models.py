"""Tests for analytical models: SALS q-conversion, stretched-exponential fits (CorrDecay)
and polar profiles (PostProcFunctions). Correlation models and fits of DecayRates: test_decayrates.py."""
import numpy as np
import pytest

from DSH import SALS
from DSH import PostProcFunctions as PPF
from DSH import CorrDecay
from DSH import SharedFunctions as sf


# ---------------------------------------------------------------- SALS geometry

def test_r_to_q_small_angle_limit():
    """For small angles q ~ k * r * px_size / f."""
    r, f, wl, px = 10.0, 1e5, 0.6328, 5.0
    k = 2 * np.pi / wl
    assert SALS.r_to_q(r, f, wavelength=wl, px_size=px) == pytest.approx(k * r * px / f, rel=1e-4)


def test_r_to_q_zero_and_monotonic():
    r = np.linspace(0, 500, 50)
    q = SALS.r_to_q(r, 2e4, px_size=5.0)
    assert q[0] == 0
    assert np.all(np.diff(q) > 0)
    # aberration correction vanishes on the optical axis
    assert SALS.r_to_theta(0, 2e4, aberr=1e-5) == pytest.approx(0)


def test_r_to_theta_refractive_index():
    """Snell: sin(theta_in) = sin(theta_out) / n."""
    th1 = SALS.r_to_theta(100, 1e3, n=1.0)
    thn = SALS.r_to_theta(100, 1e3, n=1.33)
    assert np.sin(thn) == pytest.approx(np.sin(th1) / 1.33)


# ---------------------------------------------------------------- stretched exponential

def test_corr_decay_functions_still_in_postproc():
    """They were moved from PostProcFunctions to CorrDecay: old code must keep working."""
    for name in ['stretched_exp', 'coarse_grain_to_raw', 'fit_stretched_exponential',
                 'make_diagnostic_plots', 'correlation_decay_analysis']:
        assert getattr(PPF, name) is getattr(CorrDecay, name)


def test_stretched_exp_values():
    assert CorrDecay.stretched_exp(0, 1.0, 1.0) == pytest.approx(1.0)
    assert CorrDecay.stretched_exp(2.0, 2.0, 1.5) == pytest.approx(np.exp(-1))
    assert CorrDecay.stretched_exp(1e6, 1.0, 1.0, B=0.1, A=0.9) == pytest.approx(0.1)


def test_fit_stretched_exponential_recovers_parameters(rng):
    tau = np.logspace(-2, 1.5, 30)
    rel_time = np.array([[0.3, 1.0], [2.0, 5.0]])     # (ny, nx) map
    p = np.array([[1.0, 1.5], [0.9, 1.8]])
    curves = CorrDecay.stretched_exp(tau[:, None, None], rel_time, p)
    curves = curves + rng.normal(0, 1e-3, curves.shape)
    cmap4d = curves[:, None, :, :]                      # [n_tau, n_T=1, ny, nx]
    maps = CorrDecay.fit_stretched_exponential(cmap4d, tau, verbose=False)
    np.testing.assert_allclose(maps['rel_time'][0], rel_time, rtol=0.03)
    np.testing.assert_allclose(maps['p'][0], p, rtol=0.03)
    assert np.all(maps['msr'][0] < 1e-5)
    # integral relaxation time: rel_time * Gamma(1 + 1/p); equals rel_time for p=1
    assert maps['rel_time_int'][0, 0, 0] == pytest.approx(maps['rel_time'][0, 0, 0], rel=0.05)


def test_fit_stretched_exponential_with_baseline(rng):
    tau = np.logspace(-2, 2, 40)
    y = CorrDecay.stretched_exp(tau, 1.0, 1.2, B=0.1, A=1.0)
    maps = CorrDecay.fit_stretched_exponential(y[:, None, None, None], tau, fit_B=True, verbose=False)
    assert maps['B'][0, 0, 0] == pytest.approx(0.1, abs=5e-3)
    assert maps['rel_time'][0, 0, 0] == pytest.approx(1.0, rel=0.02)


def test_fit_skips_curves_with_too_few_points():
    tau = np.array([0.1, 1.0, 10.0])
    cmap4d = np.full((3, 1, 1, 1), np.nan)
    cmap4d[0] = 0.9
    maps = CorrDecay.fit_stretched_exponential(cmap4d, tau, verbose=False)
    assert np.isnan(maps['rel_time'][0, 0, 0])


# ---------------------------------------------------------------- polar profiles
# Regression: these functions called GenerateGrid2D, renamed SharedFunctions.PixelCoordGrid
# in 2023, and failed with NameError / AttributeError. Test images are built on the same grid.

def test_probe_location_without_coords():
    matrix = np.arange(12 * 15, dtype=float).reshape(12, 15)
    x, y = sf.PixelCoordGrid(matrix.shape)
    i, j = 7, 4
    assert PPF.ProbeLocation2D((x[i, j], y[i, j]), matrix) == matrix[i, j]


def test_radial_average_of_angle_map():
    shape, center = (61, 81), [40, 30]
    _, theta = sf.PixelCoordGrid(shape, center=center, coords='polar')
    angles, prof = PPF.radialAverage(theta, nbins=8, center=center, r_range=[5, 25], returnangles=True)
    np.testing.assert_allclose(prof, angles, atol=0.05)


def test_find_azimuthal_extrema_of_rotated_pattern():
    shape, center, theta0 = (81, 81), [40, 40], 0.4
    _, theta = sf.PixelCoordGrid(shape, center=center, coords='polar')
    arr = np.cos(theta - theta0)  # maximum at theta0
    ext_pos, ext_val, res_r, quad_id = PPF.FindAzimuthalExtrema(arr, center=center, search_start=[0.2],
                                                                 extrema_ismin=False, r_step=5)
    valid = np.isfinite(ext_pos[:, 0])
    assert valid.sum() >= 3
    np.testing.assert_allclose(ext_pos[valid, 0], theta0, atol=0.05)
    assert quad_id.shape == arr.shape


# ---------------------------------------------------------------- pixel coordinates and polar profiles

def test_pixel_coord_grid_pitch():
    """Regression: coordinates came from np.linspace(0, N, N), i.e. a pixel pitch of N/(N-1)
    ((5,5) image: x = 0, 1.25, 2.5, 3.75, 5), which also shifted the center by center/N."""
    x, y = sf.PixelCoordGrid((3, 4))
    yy, xx = np.indices((3, 4))
    np.testing.assert_allclose(x, xx)
    np.testing.assert_allclose(y, yy)
    r, theta = sf.PixelCoordGrid((512, 512), center=[256, 256], coords='polar')
    np.testing.assert_allclose(r, np.hypot(*(np.indices((512, 512)) - 256)), atol=1e-12)
    assert r[256, 256] == 0
    # with an extent, pixel j is at x_left + j*(x_right-x_left)/N
    x, _ = sf.PixelCoordGrid((2, 4), extent=[0, 2, 1, 0])
    np.testing.assert_allclose(x[0], [0, 0.5, 1.0, 1.5])


def _ring_image(shape=(21, 21), center=(10, 10)):
    yy, xx = np.indices(shape)
    return np.floor(np.hypot(xx - center[0], yy - center[1])), center


def test_azimuthal_average_nans_and_stddev():
    """Regression: with masknans=True (default), one NaN pixel made every bin NaN (NaN*0 = NaN in the weighted sums);
    stddev=True gave the spread around the mean of the whole image instead of the mean of each bin."""
    img, center = _ring_image()
    ref = PPF.azimuthalAverage(img, center=center, binsize=1)
    img_nan = img.copy()
    img_nan[0, 0] = np.nan          # a corner: only the last bins contain it
    prof = PPF.azimuthalAverage(img_nan, center=center, binsize=1)
    np.testing.assert_allclose(prof[:10], ref[:10])
    np.testing.assert_allclose(prof[:10], np.arange(10), atol=1e-12)
    # each 1-pixel-wide ring of floor(r) has a single value: zero spread
    std = PPF.azimuthalAverage(img, center=center, binsize=1, stddev=True)
    np.testing.assert_allclose(std[:10], 0, atol=1e-12)
    # steps=True (failed: Python 2 zip)
    x, y = PPF.azimuthalAverage(img, center=center, binsize=1, steps=True)
    assert len(x) == len(y) == 2 * len(ref)


def test_radial_average_nans_stddev_and_bins():
    """Regression: one NaN made all angular slices NaN; stddev was taken around the mean of the whole image;
    pixels at angle pi got slice nbins+1, so the profile had nbins+1 values."""
    shape, center = (20, 20), [10, 10]
    _, theta = sf.PixelCoordGrid(shape, center=center, coords='polar')
    # right half 10, left half 0, with half-open slices [-pi/2, pi/2) like the bins (angle pi: left)
    img = np.where((theta >= -np.pi / 2) & (theta < np.pi / 2), 10.0, 0.0)
    for nbins in [4, 8]:
        prof = PPF.radialAverage(img, nbins, center)
        assert len(prof) == nbins
        np.testing.assert_allclose(prof, [0] * (nbins // 4) + [10] * (nbins // 2) + [0] * (nbins // 4))
        std = PPF.radialAverage(img, nbins, center, stddev=True)
        np.testing.assert_allclose(std, 0, atol=1e-12)
    img_nan = img.copy()
    img_nan[0, 19] = np.nan
    prof = PPF.radialAverage(img_nan, 4, center)
    assert np.isnan(prof).sum() == 0
    np.testing.assert_allclose(prof, [0, 10, 10, 0])


# ---------------------------------------------------------------- NonAffMaps smoothing kernel

def test_nonaff_gauss_kernel_axes():
    """Regression: the Gauss kernel was built with np.meshgrid(x, y, z) ('xy' indexing), i.e. with axes (y, x, t),
    while the data (and the Flat kernel) are (t, y, x): the smoothing in time was applied along x."""
    from DSH import NonAffMaps as NAM
    specs = {'type': 'Gauss', 'sigma_xy': 1.0, 'sigma_z': 4.0, 'size_xy': 4, 'size_z': 16}
    ker = NAM.NonAffMaps.LoadKernel(None, specs)
    flat = NAM.NonAffMaps.LoadKernel(None, dict(specs, type='Flat'))
    assert ker.shape == flat.shape == (33, 9, 9)
    assert ker.sum() == pytest.approx(1.0)
    # widths (standard deviations) along (t, y, x): sigma/sqrt(2) (sigma is the 1/e half-width)
    coords = np.indices(ker.shape) - np.array(ker.shape)[:, None, None, None] // 2
    std = np.sqrt([np.sum(ker * c ** 2) for c in coords])
    np.testing.assert_allclose(std, np.array([4.0, 1.0, 1.0]) / np.sqrt(2), rtol=5e-3)  # sampled on pixels
