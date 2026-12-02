"""Tests for DSH.DecayRates: correlation models and their inversion, fits at constant rate,
time-resolved (quasi-stationary) analysis, regularized fits of rates varying in time, and the
names still exposed by RateMaps."""
import os
import warnings

import numpy as np
import pytest

from DSH import CorrDecay
from DSH import CorrMaps as CM
from DSH import DecayRates as DR
from DSH import Kernel
from DSH import MIfile as MI
from DSH import RateMaps as RM


# ---------------------------------------------------------------- RateMaps still exposes the moved names

MOVED_NAMES = ['g2m1_parab', 'g2m1_affine', 'g2m1_strexp', 'g2m1_sample', 'invert_monotonic', 'invert_strexp',
               'compute_displ_multilag', 'fit_rate_corr', 'fit_strexp_corr', 'log_prior_corr', 'log_likelihood_corr',
               'log_posterior_corr', 'corr_std_calc', '_in_yrange', '_finite_mean', '_validate_yrange',
               '_validate_process_options']


@pytest.mark.parametrize('name', MOVED_NAMES)
def test_ratemaps_reexports_moved_functions(name):
    """The functions moved from RateMaps to DecayRates are still available from RateMaps."""
    assert getattr(RM, name) is getattr(DR, name)


def test_ratemaps_former_private_names():
    assert RM._corr_model is DR.corr_model and RM._corr_inverter is DR.corr_inverter


# ---------------------------------------------------------------- Models and inversion

@pytest.mark.parametrize('model', [DR.g2m1_parab, DR.g2m1_affine])
def test_g2m1_models_limits(model):
    dr = np.array([1e-6, 0.5, 1.0, 2.0])
    g = model(dr, 1.0)
    assert g[0] == pytest.approx(1.0, abs=1e-4)      # no displacement -> full correlation
    assert np.all(np.diff(g) < 0)                    # decorrelates monotonically at small dr
    assert np.all((g >= 0) & (g <= 1 + 1e-9))


def test_g2m1_q_scaling():
    """Correlation depends only on q*dr."""
    dr = np.linspace(0.1, 2, 5)
    np.testing.assert_allclose(DR.g2m1_parab(dr, 2.0), DR.g2m1_parab(2 * dr, 1.0))


@pytest.mark.parametrize('profile', ['Parabolic', 'Affine'])
def test_lut_inversion_roundtrip(profile):
    lut = DR.g2m1_sample(zProfile=profile, step_dr=1e-4)
    dr_true = np.array([0.1, 0.5, 1.0, 1.5])
    g = DR.g2m1_sample(zProfile=profile, sample_dr=dr_true)
    np.testing.assert_allclose(DR.invert_monotonic(g, lut), dr_true, atol=2e-3)


def test_invert_monotonic_keeps_nans():
    lut = DR.g2m1_sample(step_dr=1e-3)
    res = DR.invert_monotonic(np.array([np.nan, 0.5]), lut)
    assert np.isnan(res[0]) and np.isfinite(res[1])


def test_invert_monotonic_any_shape_and_overflow():
    """invert_monotonic() works on arrays of any shape (it was 1D only), element by element."""
    lut = DR.g2m1_sample(step_dr=1e-3)
    data = np.array([[0.9, 0.5, np.nan], [0.2, 1.2, 0.0005]])
    res = DR.invert_monotonic(data, lut)
    np.testing.assert_array_equal(res.reshape(-1), DR.invert_monotonic(data.reshape(-1), lut))
    assert res[1, 1] == pytest.approx(1e-3)      # above the LUT: smallest displacement
    assert res[1, 2] == pytest.approx(4.5)       # below the LUT: largest displacement
    res_nan = DR.invert_monotonic(data, lut, overflow_to_nan=True)
    assert np.isnan(res_nan[1, 2]) and np.isfinite(res_nan[1, 1])


def test_compute_displ_multilag():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    res = DR.compute_displ_multilag(v, np.array([1, 2]), dt=0.5)
    # element [i, j] = dt * sum(v[j+1 : j+lag+1])  (cumulative-sum difference)
    np.testing.assert_allclose(res[0, :3], 0.5 * np.array([2, 3, 4]))
    np.testing.assert_allclose(res[1, :2], 0.5 * np.array([5, 7]))
    assert np.isnan(res[0, 3]) and np.all(np.isnan(res[1, 2:]))
    # lags can be a list
    np.testing.assert_array_equal(DR.compute_displ_multilag(v, [1, 2], dt=0.5), res)


def test_integral_operator_matches_compute_displ_multilag(rng):
    v = rng.uniform(0.5, 2.0, 30)
    lags = [1, 2, 5, 7]
    A = DR.integral_operator(len(v), lags, dt=0.2)
    displ = DR.compute_displ_multilag(v, lags, dt=0.2)
    res = (A @ v).reshape(displ.shape)
    valid = np.isfinite(displ)
    np.testing.assert_allclose(res[valid], displ[valid])
    assert np.all(res[~valid] == 0)
    with pytest.raises(ValueError):
        DR.integral_operator(10, [0, 1])


def test_corr_from_rate(rng):
    """Forward model: the model applied to the integrals of the rate; with image times, the integrals use the
    actual time intervals (uniform times give the same result as dt)"""
    rate = rng.uniform(0.5, 2.0, 30)
    lags = [1, 2, 5]
    expected = 0.1 + 0.8 * DR.g2m1_parab(DR.compute_displ_multilag(rate, lags, dt=0.2), 2.0)
    np.testing.assert_allclose(DR.corr_from_rate(rate, lags, dt=0.2, q=2.0, d0=0.9, baseline=0.1), expected)
    np.testing.assert_allclose(DR.corr_from_rate(rate, lags, times=np.arange(30) * 0.2, q=2.0, d0=0.9, baseline=0.1), expected)
    times = np.cumsum(rng.uniform(0.1, 0.5, 30))
    res = DR.corr_from_rate(rate, lags, times=times, z_profile='StrExp', beta=1.5)
    for i, lag in enumerate(lags):
        for j in [0, 7, 30 - lag - 1]:
            D = np.sum(rate[j+1:j+lag+1] * np.diff(times)[j:j+lag])
            assert res[i, j] == pytest.approx(np.exp(-D ** 1.5))
        assert np.all(np.isnan(res[i, 30 - lag:]))
    with pytest.raises(ValueError, match='one element per time'):
        DR.corr_from_rate(rate, lags, times=times[:-1])


G2M1_MODELS = [DR.g2m1_parab, DR.g2m1_affine, DR.g2m1_strexp,
               lambda displ, q, **kw: DR.g2m1_strexp(displ, q, beta=0.5, **kw),
               lambda displ, q, **kw: DR.g2m1_strexp(displ, q, beta=2.0, **kw)]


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
    np.testing.assert_allclose(DR.g2m1_strexp(dr, 2.0), np.exp(-2 * dr))
    np.testing.assert_allclose(DR.g2m1_strexp(dr, 1.0, beta=2.0), np.exp(-dr ** 2))
    # same convention as CorrDecay.stretched_exp(), with rel_time = 1/rate
    np.testing.assert_allclose(DR.g2m1_strexp(dr, 1.0, d0=0.9, baseline=0.1, beta=0.7),
                               CorrDecay.stretched_exp(dr, 1.0, 0.7, B=0.1, A=0.9))


@pytest.mark.parametrize('beta', [0.4, 1.0, 1.7])
def test_invert_strexp_roundtrip(beta):
    qdr = np.array([0.0, 0.01, 0.5, 1.0, 3.0])
    g = DR.g2m1_strexp(qdr, 1.0, d0=0.95, baseline=0.02, beta=beta)
    np.testing.assert_allclose(DR.invert_strexp(g, d0=0.95, baseline=0.02, beta=beta), qdr, atol=1e-9)
    # above d0: zero displacement; below the baseline, or NaN: NaN
    res = DR.invert_strexp(np.array([1.0, 0.01, np.nan]), d0=0.95, baseline=0.02, beta=beta)
    assert res[0] == 0 and np.all(np.isnan(res[1:]))


def test_g2m1_sample_strexp():
    lut = DR.g2m1_sample(zProfile='StrExp', beta=1.5, step_dr=1e-4)
    assert np.all(np.diff(lut[1]) > 0)  # correlations increasing, as needed by invert_monotonic
    dr_true = np.array([0.1, 0.5, 1.0, 1.5])
    g = DR.g2m1_sample(zProfile='StrExp', beta=1.5, sample_dr=dr_true)
    np.testing.assert_allclose(DR.invert_monotonic(g, lut), dr_true, atol=2e-3)


def test_g2m1_sample_unknown_profile():
    with pytest.raises(ValueError):
        DR.g2m1_sample(zProfile='Unknown')


def test_corr_model_and_inverter_validate():
    with pytest.raises(ValueError):
        DR.corr_model('Unknown')
    with pytest.raises(ValueError):
        DR.corr_model('StrExp', beta=0)
    with pytest.raises(ValueError):
        DR.corr_inverter('Unknown')
    model, max_dr = DR.corr_model('strexp', beta=2.0)  # case insensitive
    assert model(1.0, 1.0) == pytest.approx(np.exp(-1)) and max_dr == pytest.approx(np.sqrt(-np.log(1e-4)))


@pytest.mark.parametrize('profile, beta', [('Parabolic', 1.0), ('Affine', 1.0), ('StrExp', 1.0), ('StrExp', 1.6)])
def test_invert_corr_roundtrip(profile, beta):
    """invert_corr() gives displacements, in units of 1/q, from correlations of any shape."""
    q = 4.25
    model = DR.corr_model(profile, beta)[0]
    displ = np.array([[0.02, 0.1, 0.2], [0.3, 0.4, np.nan]])
    corr = model(displ, q)
    np.testing.assert_allclose(DR.invert_corr(corr, profile, q=q, beta=beta), displ, atol=2e-3 / q)
    # d0 and baseline
    corr = model(displ, q, d0=0.9, baseline=0.05)
    np.testing.assert_allclose(DR.invert_corr(corr, profile, q=q, beta=beta, d0=0.9, baseline=0.05), displ, atol=2e-3 / q)


# ---------------------------------------------------------------- Fits at constant rate

@pytest.mark.parametrize('model', [DR.g2m1_parab, DR.g2m1_affine,
                                   lambda displ, q: DR.g2m1_strexp(displ, q, beta=0.8)])
def test_fit_rate_corr(model):
    """Nonlinear fit of correlations with model(rate*dt + offset): gives back rate and offset."""
    q, rate, offset = 4.25, 0.3, 0.02
    dt = np.array([-0.4, -0.2, 0.2, 0.4, 0.8, np.nan])
    corr = model(rate * dt + offset, q)
    corr[-2] = np.nan  # NaNs are ignored
    fit_rate, fit_offset, rss, rate_err = DR.fit_rate_corr(dt, corr, model, q=q, offset=None)
    assert fit_rate == pytest.approx(rate, rel=1e-5) and fit_offset == pytest.approx(offset, abs=1e-6)
    assert rss < 1e-12 and rate_err < 1e-4
    # fixed offset (0): only the rate is fitted. Unsigned lags (|dt|)
    corr0 = model(rate * np.abs(dt), q)
    fit_rate, fit_offset, rss, _ = DR.fit_rate_corr(np.abs(dt), corr0, model, q=q)
    assert fit_rate == pytest.approx(rate, rel=1e-5) and fit_offset == 0


def test_fit_rate_corr_not_enough_data():
    model = DR.g2m1_parab
    # only zero delay: rate undetermined
    assert np.isnan(DR.fit_rate_corr([0.0], [1.0], model)[0])
    # one delay: enough for the rate, not for rate and offset
    assert np.isfinite(DR.fit_rate_corr([0.5], [0.8], model)[0])
    assert np.isnan(DR.fit_rate_corr([0.5, 0.5], [0.8, 0.8], model, offset=None)[0])


@pytest.mark.parametrize('rate, beta', [(1.0, 1.5), (0.5, 0.6), (3.0, 2.5), (2.0, 1.0)])
def test_fit_strexp_corr_rate_and_exponent(rate, beta):
    """Fit of rate and stretching exponent: exact data give them back; with noise, within a few error bars."""
    dt = np.array([0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, -0.4])  # the sign of dt is ignored
    g = DR.g2m1_strexp(rate * dt, 1.0, beta=beta)
    fit_rate, fit_beta, rss, rate_err, beta_err = DR.fit_strexp_corr(dt, g)
    assert fit_rate == pytest.approx(rate, rel=1e-5) and fit_beta == pytest.approx(beta, rel=1e-5)
    noisy = g + 0.01 * np.random.default_rng(3).normal(size=g.shape)
    fit_rate, fit_beta, rss, rate_err, beta_err = DR.fit_strexp_corr(dt, noisy)
    assert abs(fit_rate - rate) < 4 * rate_err and abs(fit_beta - beta) < 4 * beta_err


def test_fit_strexp_corr_q_d0_baseline_and_bounds():
    dt = np.linspace(0.05, 2, 12)
    g = DR.g2m1_strexp(0.4 * dt, 2.5, d0=0.9, baseline=0.05, beta=1.7)
    res = DR.fit_strexp_corr(dt, g, q=2.5, d0=0.9, baseline=0.05)
    assert res[0] == pytest.approx(0.4, rel=1e-5) and res[1] == pytest.approx(1.7, rel=1e-5)
    # beta restricted below its true value: the best fit sits on the bound
    assert DR.fit_strexp_corr(dt, g, q=2.5, d0=0.9, baseline=0.05, beta_bounds=(0.2, 1.2))[1] == pytest.approx(1.2)
    with pytest.raises(ValueError):
        DR.fit_strexp_corr(dt, g, beta_bounds=(2, 1))


def test_fit_strexp_corr_not_enough_data():
    assert np.all(np.isnan(DR.fit_strexp_corr([0.1, 0.1, 0.0], [0.9, 0.9, 1.0])))
    assert np.isfinite(DR.fit_strexp_corr([0.1, 0.3], [0.9, 0.6])[0])


@pytest.mark.parametrize('method, rate, offset', [('linfit', 0.7, 0.05), ('lstsq_wint', 0.7, 0.05), ('lstsq', 0.7, 0.0),
                                                  ('mean', 0.7, 0.0)])
def test_fit_rate_displ_methods(method, rate, offset):
    dt = np.array([0.1, 0.2, 0.4, 0.8, np.nan, 1.0])
    dr = rate * dt + offset
    dr[-1] = np.nan  # NaNs are ignored
    res_rate, res_offset, err = DR.fit_rate_displ(dt, dr, method=method)
    assert res_rate == pytest.approx(rate) and res_offset == pytest.approx(offset, abs=1e-12)
    if method == 'linfit':
        assert err == pytest.approx(0, abs=1e-6)         # standard error on the slope (rounding: ~1e-8 with recent SciPy)


def test_fit_rate_displ_special_cases():
    # no data at nonzero delay
    assert np.all(np.isnan(DR.fit_rate_displ([0.0, np.nan], [0.0, 1.0])))
    # 'linfit' with a single delay: the intercept is the given offset
    assert DR.fit_rate_displ([0.5, 0.5], [0.4, 0.6], method='linfit', offset=0.1) == (pytest.approx(0.8), 0.1, pytest.approx(np.nan, nan_ok=True))
    # 'mean' skips the zero delay; its error is the spread of point-wise slopes
    rate, _, err = DR.fit_rate_displ([0.0, 1.0, 2.0], [0.0, 1.0, 3.0], method='mean')
    assert rate == pytest.approx(1.25) and err == pytest.approx(0.25)
    with pytest.raises(ValueError):
        DR.fit_rate_displ([1.0], [1.0], method='unknown')


# ---------------------------------------------------------------- Time-resolved, quasi-stationary analysis

def test_signed_timetrace():
    corr = np.arange(2 * 6, dtype=float).reshape(2, 6) + 0.5   # [lag, time], lags 3 and 1 (unsorted)
    lags = [3, 1]
    res, lag_list, lag_flip, delays = DR.signed_timetrace(corr, lags, dt=0.5)
    assert lag_list == [3, 1, 0, 1, 3] and lag_flip == [True, True, False, False, False]
    np.testing.assert_array_equal(res[2], 1.0)
    np.testing.assert_array_equal(res[3, :5], corr[1, :5])     # c(t, t+1)
    np.testing.assert_array_equal(res[4, :3], corr[0, :3])     # c(t, t+3)
    assert np.isnan(res[3, 5]) and np.all(np.isnan(res[4, 3:]))  # beyond the last time
    np.testing.assert_array_equal(res[1, 1:], corr[1, :-1])    # c(t-1, t)
    np.testing.assert_array_equal(res[0, 3:], corr[0, :-3])    # c(t-3, t)
    assert np.all(np.isnan(res[0, :3])) and np.isnan(res[1, 0])
    np.testing.assert_array_equal(delays[[0, 4]][np.isfinite(delays[[0, 4]])], 1.5)
    # non-uniform times
    times = np.array([0.0, 1.0, 3.0, 4.0, 4.5, 6.0])
    _, _, _, delays = DR.signed_timetrace(corr, lags, times=times)
    np.testing.assert_allclose(delays[3, :5], np.diff(times))
    np.testing.assert_allclose(delays[1, 1:], np.diff(times))
    with pytest.raises(ValueError):
        DR.signed_timetrace(corr, [1, 2, 3])


LAGS = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20])


@pytest.mark.parametrize('profile, beta, q, rate', [('Parabolic', 1.0, 4.25, 0.3), ('Affine', 1.0, 4.25, 0.2),
                                                    ('StrExp', 1.0, 1.0, 1.5), ('StrExp', 1.5, 1.0, 0.8)])
@pytest.mark.parametrize('fit_corr', [False, True])
def test_rate_timetrace_constant_rate(profile, beta, q, rate, fit_corr):
    dt = 0.1
    model = DR.corr_model(profile, beta)[0]
    corr = model(DR.compute_displ_multilag(np.full(60, rate), LAGS, dt), q)
    res, offset, err, mask = DR.rate_timetrace(corr, LAGS, dt, z_profile=profile, q=q, beta=beta, method='lstsq',
                                               fit_corr=fit_corr, full_output=True)
    np.testing.assert_allclose(res, rate, rtol=1e-2)
    assert mask.shape == (2 * len(LAGS) + 1, 60) and mask.dtype == bool


def test_rate_timetrace_signed_input_and_times():
    """[lag, time] input, the same data arranged by signed_timetrace(), and uniform times give the same rates."""
    dt, t = 0.1, np.arange(200) * 0.1
    rate = 1.0 + 0.3 * np.sin(t / 4)
    corr = DR.g2m1_strexp(DR.compute_displ_multilag(rate, LAGS, dt), 1.0)
    kw = dict(z_profile='StrExp', method='linfit', symm_only=True)
    res = DR.rate_timetrace(corr, LAGS, dt, **kw)
    signed, lag_list, lag_flip, _ = DR.signed_timetrace(corr, LAGS)
    np.testing.assert_allclose(DR.rate_timetrace(signed, lag_list, dt, lag_flip=lag_flip, **kw), res)
    np.testing.assert_allclose(DR.rate_timetrace(corr, LAGS, times=t, **kw), res, rtol=1e-10)
    # slowly varying rate: quasi-stationary fits follow it
    np.testing.assert_allclose(res[5:-5], rate[5:-5], rtol=0.03)
    with pytest.raises(ValueError):
        DR.rate_timetrace(signed, lag_list, dt, lag_flip=lag_flip, times=t)
    with pytest.raises(ValueError):
        DR.rate_timetrace(corr, LAGS, dt, method='mean', fit_corr=True)


def test_rate_timetrace_nonuniform_times(rng):
    times = np.cumsum(rng.uniform(0.05, 0.15, 100))
    rate = 2.0
    lags = np.array([1, 2, 3, 5, 8])
    corr = np.full((len(lags), len(times)), np.nan)
    for i, lag in enumerate(lags):
        corr[i, :-lag] = np.exp(-rate * (times[lag:] - times[:-lag]))
    np.testing.assert_allclose(DR.rate_timetrace(corr, lags, times=times, z_profile='StrExp'), rate, rtol=1e-6)


def _write_corrmaps(root, corr, lags, fps):
    """Correlation maps [lag, time, row, column] saved as CorrMaps.Compute() does"""
    n_img, ny, nx = corr.shape[1:]
    md = {'hdr_len': 0, 'shape': [n_img, ny, nx], 'px_format': 'B', 'fps': fps, 'px_size': 1.0}
    ker = Kernel.Kernel()
    ker.Initialize(shape=5, kernel_type='Gauss', params={'sigma': 1.0}, padding=True)
    os.makedirs(root, exist_ok=True)
    maps = CM.CorrMaps(MI.MIfile(None, md), root, list(lags), ker)
    maps.ExportConfiguration()
    MI.MIfile(os.path.join(root, 'CorrMap_d0.dat'), maps.outMetaData).WriteData(np.full((n_img, ny, nx), 0.9, dtype=np.float32))
    for i, lag in enumerate(lags):
        MI.MIfile(os.path.join(root, 'CorrMap_d' + str(lag).zfill(4) + '.dat'), maps.outMetaData).WriteData(corr[i].astype(np.float32))
    return CM.LoadFromConfig(os.path.join(root, 'CorrMapsConfig.ini'), root)


def test_rate_timetrace_is_ratemaps_pixel_analysis(tmp_path, rng):
    """RateMaps.ProcessSinglePixel() gives the same result as rate_timetrace() on the pixel timetrace."""
    fps, q = 10.0, 4.25
    v = 0.4 + 0.2 * np.sin(np.arange(50) / fps)
    corr = DR.g2m1_parab(DR.compute_displ_multilag(v, LAGS, 1 / fps), q)[:, :, None, None] + rng.normal(0, 0.02, (len(LAGS), 50, 1, 2))
    corr_maps = _write_corrmaps(str(tmp_path / 'cmaps'), corr, LAGS, fps)
    rate_maps = RM.RateMaps(corr_maps, q_value=q)
    kw = dict(symm_only=True, method='linfit', conservative_cutoff=0.3, generous_cutoff=0.15)
    res = rate_maps.ProcessSinglePixel([0, 1], simpleOut=False, **kw)
    corr_tt, _, lag_list, lag_flip = corr_maps.GetCorrTimetrace([0, 1], lagFlip='BOTH', returnCoords=True)
    expected = DR.rate_timetrace(corr_tt, lag_list, 1 / fps, lag_flip=lag_flip, q=q, full_output=True, **kw)
    for a, b in zip(res, expected):
        np.testing.assert_array_equal(a, b)
    # the [lag, time] timetrace of the pixel (float32, as in the maps) gives the same rates
    np.testing.assert_allclose(DR.rate_timetrace(corr[:, :, 0, 1].astype(np.float32), LAGS, 1 / fps, q=q, **kw), res[0], rtol=1e-12)
    del rate_maps


# ---------------------------------------------------------------- All times at once: regularized fits

def _peaked_rate(t, base=0.2, amp=2.0, t0=30.0, width=1.0):
    return base + amp * np.exp(-0.5 * ((t - t0) / width) ** 2)


LAGS_LONG = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50])


def test_fit_rate_integrals_exact_data():
    dt = 0.2
    t = np.arange(300) * dt
    rate = _peaked_rate(t)
    displ = DR.compute_displ_multilag(rate, LAGS_LONG, dt)
    res, info = DR.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=1e-6, full_output=True)
    # rate[0] does not enter any integral; the end is less constrained
    np.testing.assert_allclose(res[1:-1], rate[1:-1], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(info['displ_fit'][np.isfinite(displ)], displ[np.isfinite(displ)], rtol=1e-3, atol=1e-4)
    # without the nonnegativity constraint: same result
    np.testing.assert_allclose(DR.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=1e-6, nonneg=False)[1:-1], rate[1:-1],
                               rtol=2e-3, atol=2e-3)
    # weights=0 removes data: with only the first lag, the result is the same as with all lags (exact data)
    weights = np.zeros_like(displ)
    weights[0] = 1
    np.testing.assert_allclose(DR.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=1e-6, weights=weights)[1:-1], rate[1:-1],
                               rtol=2e-3, atol=2e-3)


def test_fit_rate_integrals_regularization_smooths(rng):
    dt = 0.2
    rate = _peaked_rate(np.arange(300) * dt)
    displ = DR.compute_displ_multilag(rate, LAGS_LONG, dt) + rng.normal(0, 0.02, (len(LAGS_LONG), 300))
    rough = [DR.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=reg, full_output=True)[1]['roughness'] for reg in [1e-4, 1e-2, 1]]
    assert rough[0] > rough[1] > rough[2]
    with pytest.raises(ValueError):
        DR.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=-1)
    with pytest.raises(ValueError):
        DR.fit_rate_integrals(displ, LAGS_LONG, dt, reg_order=3)
    with pytest.raises(ValueError):
        DR.fit_rate_integrals(displ[:3], LAGS_LONG, dt)


@pytest.mark.parametrize('fit_corr', [False, True])
def test_fit_rate_regularized_beats_quasi_stationary(rng, fit_corr):
    """A peak of the rate shorter than the correlation time: the quasi-stationary fit (rate_timetrace())
    smears it, the regularized fit of all times follows it."""
    dt = 0.2
    t = np.arange(300) * dt
    rate = _peaked_rate(t)
    corr = DR.g2m1_strexp(DR.compute_displ_multilag(rate, LAGS_LONG, dt), 1.0) + rng.normal(0, 0.02, (len(LAGS_LONG), 300))
    res, info = DR.fit_rate_regularized(corr, LAGS_LONG, dt, z_profile='StrExp', reg_param=1e-2, fit_corr=fit_corr, full_output=True)
    peak = slice(int(26 / dt), int(34 / dt))
    err_reg = np.median(np.abs(res[peak] / rate[peak] - 1))
    qs = DR.rate_timetrace(corr, LAGS_LONG, dt, z_profile='StrExp', symm_only=True)
    err_qs = np.median(np.abs(qs[peak] / rate[peak] - 1))
    assert err_reg < 0.04 and err_reg < err_qs / 2
    assert info['success'] and info['chi2'] < 2 * 0.02 ** 2
    assert info['corr_fit'].shape == corr.shape and info['mask'].shape == corr.shape


def test_fit_rate_regularized_flow_with_q(rng):
    """Parabolic flow: the rate is a velocity, in units of 1/q per unit time."""
    q, dt = 4.25, 0.1
    v = 0.3 + 0.2 * np.exp(-0.5 * ((np.arange(200) * dt - 10) / 2) ** 2)
    corr = DR.g2m1_parab(DR.compute_displ_multilag(v, LAGS, dt), q) + rng.normal(0, 0.01, (len(LAGS), 200))
    for fit_corr in [False, True]:
        res = DR.fit_rate_regularized(corr, LAGS, dt, z_profile='Parabolic', q=q, reg_param=1e-2, fit_corr=fit_corr)
        assert np.median(np.abs(res[5:-5] / v[5:-5] - 1)) < 0.03


def test_fit_rate_regularized_guess_and_range(rng):
    dt = 0.2
    rate = _peaked_rate(np.arange(200) * dt, t0=20)
    corr = DR.g2m1_strexp(DR.compute_displ_multilag(rate, LAGS_LONG, dt), 1.0) + rng.normal(0, 0.02, (len(LAGS_LONG), 200))
    res = DR.fit_rate_regularized(corr, LAGS_LONG, dt, z_profile='StrExp', rate_guess=np.full(200, 0.5))
    assert np.median(np.abs(res[5:-5] / rate[5:-5] - 1)) < 0.05
    _, info = DR.fit_rate_regularized(corr, LAGS_LONG, dt, z_profile='StrExp', corr_range=[0.2, 0.9], full_output=True)
    fitted = corr[info['mask']]
    assert np.all((fitted >= 0.2) & (fitted <= 0.9))


# ---------------------------------------------------------------- Monte-Carlo

def test_corr_std_calc_increases_at_low_correlation():
    std = DR.corr_std_calc(np.array([0.9, 0.5, 0.1]))
    assert np.all(np.diff(std) > 0)


def test_log_posterior_is_maximal_near_true_rate():
    dt, lags = 0.1, np.array([1, 2, 4, 8])
    rate = np.full(30, 1.5)
    corr = DR.g2m1_strexp(DR.compute_displ_multilag(rate, lags, dt), 1.0)
    model = DR.corr_model('StrExp')[0]
    def logp(r):
        return DR.log_posterior_corr(np.concatenate([[1.0, 0.0], np.full(30, r)]), model, corr, np.full(corr.shape, 0.02),
                                     None, None, lags, dt, 1.0)
    assert logp(1.5) > logp(1.4) and logp(1.5) > logp(1.6)


def test_mc_start_positions():
    """Walkers spread around the prior averages, relative to the averages, or to the standard deviations where
    the averages are 0; emcee needs walkers that are linearly independent (its walkers_independent() check)"""
    avg, std = np.array([1.0, 0.0, 2.0, -3.0, 2.0]), np.array([0.01, 0.01, 0.5, 0.5, 0.5])
    np.random.seed(0)
    pos = DR.mc_start_positions(avg, std, 0.1, 2000)
    assert pos.shape == (2000, 5)
    np.testing.assert_allclose(np.mean(pos, axis=0), avg, atol=0.02)
    np.testing.assert_allclose(np.std(pos, axis=0), 0.1 * np.array([1.0, 0.01, 2.0, 3.0, 2.0]), rtol=0.1)
    # same values as the former (1 + init_gauss_ball * randn) * avg where the averages are not 0
    np.random.seed(1)
    pos = DR.mc_start_positions(avg, std, 0.1, 16)
    np.random.seed(1)
    old = (1 + 0.1 * np.random.randn(16, 5)) * avg
    np.testing.assert_allclose(pos[:, avg != 0], old[:, avg != 0])
    # linear independence, as tested by emcee
    C = pos - np.mean(pos, axis=0)
    C /= np.max(np.abs(C), axis=0)
    C /= np.sqrt(np.sum(C ** 2, axis=0))
    assert np.all(np.isfinite(C)) and np.linalg.cond(C.astype(float)) <= 1e8


def test_mc_sample_rates():
    pytest.importorskip('emcee')
    dt, lags = 0.1, np.array([1, 2, 4])
    rate = np.full(5, 1.0)
    corr = DR.g2m1_strexp(DR.compute_displ_multilag(rate, lags, dt), 1.0)
    np.random.seed(0)
    chain = DR.mc_sample_rates(corr, lags, dt, [rate, 0.5 * rate], [[1.0, 0.0], [0.01, 0.01]], 0.01, nwalkers=16, nsteps=20,
                               z_profile='StrExp')
    assert chain.shape == (16, 20, 7)
