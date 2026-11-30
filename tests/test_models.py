"""Tests for analytical models: VelMaps correlation models, SALS q-conversion,
stretched-exponential fits (CorrDecay) and polar profiles (PostProcFunctions)."""
import numpy as np
import pytest

from DSH import VelMaps as VM
from DSH import SALS
from DSH import PostProcFunctions as PPF
from DSH import CorrDecay
from DSH import SharedFunctions as sf


# ---------------------------------------------------------------- VelMaps

@pytest.mark.parametrize('model', [VM.g2m1_parab, VM.g2m1_affine])
def test_g2m1_models_limits(model):
    dr = np.array([1e-6, 0.5, 1.0, 2.0])
    g = model(dr, 1.0)
    assert g[0] == pytest.approx(1.0, abs=1e-4)      # no displacement -> full correlation
    assert np.all(np.diff(g) < 0)                    # decorrelates monotonically at small dr
    assert np.all((g >= 0) & (g <= 1 + 1e-9))


def test_g2m1_q_scaling():
    """Correlation depends only on q*dr."""
    dr = np.linspace(0.1, 2, 5)
    np.testing.assert_allclose(VM.g2m1_parab(dr, 2.0), VM.g2m1_parab(2 * dr, 1.0))


@pytest.mark.parametrize('profile', ['Parabolic', 'Affine'])
def test_lut_inversion_roundtrip(profile):
    lut = VM.g2m1_sample(zProfile=profile, step_dr=1e-4)
    dr_true = np.array([0.1, 0.5, 1.0, 1.5])
    g = VM.g2m1_sample(zProfile=profile, sample_dr=dr_true)
    np.testing.assert_allclose(VM.invert_monotonic(g, lut), dr_true, atol=2e-3)


def test_invert_monotonic_keeps_nans():
    lut = VM.g2m1_sample(step_dr=1e-3)
    res = VM.invert_monotonic(np.array([np.nan, 0.5]), lut)
    assert np.isnan(res[0]) and np.isfinite(res[1])


def test_compute_displ_multilag():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    res = VM.compute_displ_multilag(v, np.array([1, 2]), dt=0.5)
    # element [i, j] = dt * sum(v[j+1 : j+lag+1])  (cumulative-sum difference)
    np.testing.assert_allclose(res[0, :3], 0.5 * np.array([2, 3, 4]))
    np.testing.assert_allclose(res[1, :2], 0.5 * np.array([5, 7]))
    assert np.isnan(res[0, 3]) and np.all(np.isnan(res[1, 2:]))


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
