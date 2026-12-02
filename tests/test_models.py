"""Tests for analytical models: RateMaps correlation models, SALS q-conversion,
stretched-exponential fits (CorrDecay) and polar profiles (PostProcFunctions)."""
import warnings

import numpy as np
import pytest

from DSH import RateMaps as RM
from DSH import SALS
from DSH import PostProcFunctions as PPF
from DSH import CorrDecay
from DSH import SharedFunctions as sf


# ---------------------------------------------------------------- RateMaps

@pytest.mark.parametrize('model', [RM.g2m1_parab, RM.g2m1_affine])
def test_g2m1_models_limits(model):
    dr = np.array([1e-6, 0.5, 1.0, 2.0])
    g = model(dr, 1.0)
    assert g[0] == pytest.approx(1.0, abs=1e-4)      # no displacement -> full correlation
    assert np.all(np.diff(g) < 0)                    # decorrelates monotonically at small dr
    assert np.all((g >= 0) & (g <= 1 + 1e-9))


def test_g2m1_q_scaling():
    """Correlation depends only on q*dr."""
    dr = np.linspace(0.1, 2, 5)
    np.testing.assert_allclose(RM.g2m1_parab(dr, 2.0), RM.g2m1_parab(2 * dr, 1.0))


@pytest.mark.parametrize('profile', ['Parabolic', 'Affine'])
def test_lut_inversion_roundtrip(profile):
    lut = RM.g2m1_sample(zProfile=profile, step_dr=1e-4)
    dr_true = np.array([0.1, 0.5, 1.0, 1.5])
    g = RM.g2m1_sample(zProfile=profile, sample_dr=dr_true)
    np.testing.assert_allclose(RM.invert_monotonic(g, lut), dr_true, atol=2e-3)


def test_invert_monotonic_keeps_nans():
    lut = RM.g2m1_sample(step_dr=1e-3)
    res = RM.invert_monotonic(np.array([np.nan, 0.5]), lut)
    assert np.isnan(res[0]) and np.isfinite(res[1])


def test_compute_displ_multilag():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    res = RM.compute_displ_multilag(v, np.array([1, 2]), dt=0.5)
    # element [i, j] = dt * sum(v[j+1 : j+lag+1])  (cumulative-sum difference)
    np.testing.assert_allclose(res[0, :3], 0.5 * np.array([2, 3, 4]))
    np.testing.assert_allclose(res[1, :2], 0.5 * np.array([5, 7]))
    assert np.isnan(res[0, 3]) and np.all(np.isnan(res[1, 2:]))


# ---------------------------------------------------------------- RateMaps: models and fits

G2M1_MODELS = [RM.g2m1_parab, RM.g2m1_affine, RM.g2m1_strexp,
               lambda displ, q, **kw: RM.g2m1_strexp(displ, q, beta=0.5, **kw),
               lambda displ, q, **kw: RM.g2m1_strexp(displ, q, beta=2.0, **kw)]


@pytest.mark.parametrize('model', G2M1_MODELS)
def test_g2m1_models_zero_displacement_and_symmetry(model):
    """Models are 1 at zero displacement (g2m1_parab gave NaN), and even in the displacement."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        g = model(np.array([0.0, 0.3, -0.3, np.nan]), 2.0)
    assert g[0] == 1.0
    assert g[1] == pytest.approx(g[2]) and g[1] < 1
    assert np.isnan(g[3])
    assert model(0.0, 1.0) == 1.0


@pytest.mark.parametrize('model', G2M1_MODELS)
def test_g2m1_models_d0_baseline(model):
    """d0 and baseline (ignored before) rescale the model: d0 at zero displacement, baseline when decorrelated."""
    dr = np.array([0.0, 0.2, 0.7])
    g = model(dr, 1.5)
    np.testing.assert_allclose(model(dr, 1.5, d0=0.8, baseline=0.05), 0.05 + 0.75 * g)
    assert model(0.0, 1.5, d0=0.8, baseline=0.05) == pytest.approx(0.8)


def test_g2m1_strexp():
    dr = np.linspace(0, 3, 7)
    np.testing.assert_allclose(RM.g2m1_strexp(dr, 2.0), np.exp(-2 * dr))
    np.testing.assert_allclose(RM.g2m1_strexp(dr, 1.0, beta=2.0), np.exp(-dr ** 2))
    # same convention as CorrDecay.stretched_exp(), with rel_time = 1/rate
    np.testing.assert_allclose(RM.g2m1_strexp(dr, 1.0, d0=0.9, baseline=0.1, beta=0.7),
                               CorrDecay.stretched_exp(dr, 1.0, 0.7, B=0.1, A=0.9))


@pytest.mark.parametrize('beta', [0.4, 1.0, 1.7])
def test_invert_strexp_roundtrip(beta):
    qdr = np.array([0.0, 0.01, 0.5, 1.0, 3.0])
    g = RM.g2m1_strexp(qdr, 1.0, d0=0.95, baseline=0.02, beta=beta)
    np.testing.assert_allclose(RM.invert_strexp(g, d0=0.95, baseline=0.02, beta=beta), qdr, atol=1e-9)
    # above d0: zero displacement; below the baseline, or NaN: NaN
    res = RM.invert_strexp(np.array([1.0, 0.01, np.nan]), d0=0.95, baseline=0.02, beta=beta)
    assert res[0] == 0 and np.all(np.isnan(res[1:]))


def test_g2m1_sample_strexp():
    lut = RM.g2m1_sample(zProfile='StrExp', beta=1.5, step_dr=1e-4)
    assert np.all(np.diff(lut[1]) > 0)  # correlations increasing, as needed by invert_monotonic
    dr_true = np.array([0.1, 0.5, 1.0, 1.5])
    g = RM.g2m1_sample(zProfile='StrExp', beta=1.5, sample_dr=dr_true)
    np.testing.assert_allclose(RM.invert_monotonic(g, lut), dr_true, atol=2e-3)


def test_g2m1_sample_unknown_profile():
    with pytest.raises(ValueError):
        RM.g2m1_sample(zProfile='Unknown')


@pytest.mark.parametrize('model', [RM.g2m1_parab, RM.g2m1_affine,
                                   lambda displ, q: RM.g2m1_strexp(displ, q, beta=0.8)])
def test_fit_rate_corr(model):
    """Nonlinear fit of correlations with model(rate*dt + offset): gives back rate and offset."""
    q, rate, offset = 4.25, 0.3, 0.02
    dt = np.array([-0.4, -0.2, 0.2, 0.4, 0.8, np.nan])
    corr = model(rate * dt + offset, q)
    corr[-2] = np.nan  # NaNs are ignored
    fit_rate, fit_offset, rss, rate_err = RM.fit_rate_corr(dt, corr, model, q=q, offset=None)
    assert fit_rate == pytest.approx(rate, rel=1e-5) and fit_offset == pytest.approx(offset, abs=1e-6)
    assert rss < 1e-12 and rate_err < 1e-4
    # fixed offset (0): only the rate is fitted. Unsigned lags (|dt|)
    corr0 = model(rate * np.abs(dt), q)
    fit_rate, fit_offset, rss, _ = RM.fit_rate_corr(np.abs(dt), corr0, model, q=q)
    assert fit_rate == pytest.approx(rate, rel=1e-5) and fit_offset == 0


def test_fit_rate_corr_not_enough_data():
    model = RM.g2m1_parab
    # only zero delay: rate undetermined
    assert np.isnan(RM.fit_rate_corr([0.0], [1.0], model)[0])
    # one delay: enough for the rate, not for rate and offset
    assert np.isfinite(RM.fit_rate_corr([0.5], [0.8], model)[0])
    assert np.isnan(RM.fit_rate_corr([0.5, 0.5], [0.8, 0.8], model, offset=None)[0])


@pytest.mark.parametrize('rate, beta', [(1.0, 1.5), (0.5, 0.6), (3.0, 2.5), (2.0, 1.0)])
def test_fit_strexp_corr_rate_and_exponent(rate, beta):
    """Fit of rate and stretching exponent: exact data give them back; with noise, within a few error bars."""
    dt = np.array([0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, -0.4])  # the sign of dt is ignored
    g = RM.g2m1_strexp(rate * dt, 1.0, beta=beta)
    fit_rate, fit_beta, rss, rate_err, beta_err = RM.fit_strexp_corr(dt, g)
    assert fit_rate == pytest.approx(rate, rel=1e-5) and fit_beta == pytest.approx(beta, rel=1e-5)
    noisy = g + 0.01 * np.random.default_rng(3).normal(size=g.shape)
    fit_rate, fit_beta, rss, rate_err, beta_err = RM.fit_strexp_corr(dt, noisy)
    assert abs(fit_rate - rate) < 4 * rate_err and abs(fit_beta - beta) < 4 * beta_err


def test_fit_strexp_corr_q_d0_baseline_and_bounds():
    dt = np.linspace(0.05, 2, 12)
    g = RM.g2m1_strexp(0.4 * dt, 2.5, d0=0.9, baseline=0.05, beta=1.7)
    res = RM.fit_strexp_corr(dt, g, q=2.5, d0=0.9, baseline=0.05)
    assert res[0] == pytest.approx(0.4, rel=1e-5) and res[1] == pytest.approx(1.7, rel=1e-5)
    # beta restricted below its true value: the best fit sits on the bound
    assert RM.fit_strexp_corr(dt, g, q=2.5, d0=0.9, baseline=0.05, beta_bounds=(0.2, 1.2))[1] == pytest.approx(1.2)
    with pytest.raises(ValueError):
        RM.fit_strexp_corr(dt, g, beta_bounds=(2, 1))


def test_fit_strexp_corr_not_enough_data():
    assert np.all(np.isnan(RM.fit_strexp_corr([0.1, 0.1, 0.0], [0.9, 0.9, 1.0])))
    assert np.isfinite(RM.fit_strexp_corr([0.1, 0.3], [0.9, 0.6])[0])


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
