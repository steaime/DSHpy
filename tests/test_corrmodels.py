"""Tests for DSH.CorrModels: correlation models (CorrModel) and their inversion, specifications of the parameters,
fits at constant rate, time-resolved (quasi-stationary) analysis with fixed and fitted parameters, and regularized
fits of rates varying in time.

The vectorized rate_timetrace() is compared with a reference implementation (_ref_rate_timetrace below), the
per-time loop of version 1.1 with the changes of version 1.2 (see CHANGELOG)."""
import logging
import warnings

import numpy as np
import pytest
import scipy.special as ssp
from scipy import ndimage as nd
from scipy import optimize
from scipy import stats

from DSH import CorrModels as CMod


# ---------------------------------------------------------------- Models

@pytest.mark.parametrize('model', [CMod.g2m1_parab, CMod.g2m1_affine])
def test_g2m1_models_limits(model):
    dr = np.array([1e-6, 0.5, 1.0, 2.0])
    g = model(dr, 1.0)
    assert g[0] == pytest.approx(1.0, abs=1e-4)      # no displacement -> full correlation
    assert np.all(np.diff(g) < 0)                    # decorrelates monotonically at small dr
    assert np.all((g >= 0) & (g <= 1 + 1e-9))


def test_g2m1_q_scaling():
    """Correlation depends only on q*dr."""
    dr = np.linspace(0.1, 2, 5)
    np.testing.assert_allclose(CMod.g2m1_parab(dr, 2.0), CMod.g2m1_parab(2 * dr, 1.0))


def test_g2m1_parab_fresnel_equals_erf():
    """The real form with Fresnel integrals (version 1.2) gives the values of the former complex erf form."""
    x = np.concatenate([np.linspace(-10, 10, 4001), np.logspace(-8, 1.5, 300)])
    x = x[x != 0]
    erf_form = (np.pi/4) * np.square(np.abs(ssp.erf(np.sqrt(-1j * x)))) / np.abs(x)
    np.testing.assert_allclose(CMod.g2m1_parab(x, 1.0), erf_form, rtol=1e-12, atol=1e-13)


G2M1_MODELS = [CMod.g2m1_parab, CMod.g2m1_affine, CMod.g2m1_strexp,
               lambda displ, q, **kw: CMod.g2m1_strexp(displ, q, beta=0.5, **kw),
               lambda displ, q, **kw: CMod.g2m1_strexp(displ, q, beta=2.0, **kw)]


@pytest.mark.parametrize('model', G2M1_MODELS)
def test_g2m1_models_zero_displacement_and_symmetry(model):
    """Models are 1 at zero displacement, and even in the displacement. NaN gives NaN, without warnings"""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        g = model(np.array([0.0, 0.3, -0.3, np.nan]), 2.0)
    assert g[0] == 1.0
    assert g[1] == pytest.approx(g[2]) and g[1] < 1
    assert np.isnan(g[3])
    assert model(0.0, 1.0) == 1.0


@pytest.mark.parametrize('model', G2M1_MODELS)
def test_g2m1_models_d0_baseline(model):
    """d0 and baseline rescale the model: d0 at zero displacement, baseline when decorrelated."""
    dr = np.array([0.0, 0.2, 0.7])
    g = model(dr, 1.5)
    np.testing.assert_allclose(model(dr, 1.5, d0=0.8, baseline=0.05), 0.05 + 0.75 * g)
    assert model(0.0, 1.5, d0=0.8, baseline=0.05) == pytest.approx(0.8)


def test_g2m1_strexp():
    dr = np.linspace(0, 3, 7)
    np.testing.assert_allclose(CMod.g2m1_strexp(dr, 2.0), np.exp(-2 * dr))
    np.testing.assert_allclose(CMod.g2m1_strexp(dr, 1.0, beta=2.0), np.exp(-dr ** 2))
    np.testing.assert_allclose(CMod.g2m1_strexp(dr, 1.0, d0=0.9, baseline=0.1, beta=0.7), 0.1 + 0.8 * np.exp(-dr ** 0.7))


def test_corr_model_basics():
    assert CMod.CorrModel('Parabolic').name == 'parabolic'            # case insensitive
    assert CMod.CorrModel('affine').params == ('d0', 'baseline')
    assert CMod.CorrModel('STREXP').params == ('d0', 'baseline', 'beta')
    assert CMod.CorrModel(CMod.CorrModel('strexp')) == CMod.CorrModel('strexp')
    assert CMod.CorrModel('strexp') != CMod.CorrModel('affine')
    assert str(CMod.CorrModel('affine')) == 'affine'
    with pytest.raises(ValueError, match='Unknown correlation model'):
        CMod.CorrModel('unknown')
    with pytest.raises(ValueError, match='not defined'):
        CMod.CorrModel('parabolic')(0.1, 1.0, beta=2.0)
    assert CMod.CorrModel('parabolic').GetValues(d0=0.9) == {'d0': 0.9, 'baseline': 0.0}
    # the call gives the same values as the g2m1 functions
    dr = np.linspace(-1, 1, 11)
    np.testing.assert_allclose(CMod.CorrModel('parabolic')(dr, 4.25, d0=0.9, baseline=0.1), CMod.g2m1_parab(dr, 4.25, 0.9, 0.1))
    np.testing.assert_allclose(CMod.CorrModel('affine')(dr, 4.25, d0=0.9), CMod.g2m1_affine(dr, 4.25, 0.9))
    np.testing.assert_allclose(CMod.CorrModel('strexp')(dr, 2.0, beta=1.4), CMod.g2m1_strexp(dr, 2.0, beta=1.4))
    assert CMod.CorrModel('parabolic').MaxDr() == 4.5 and CMod.CorrModel('affine').MaxDr() == 2.55
    assert CMod.CorrModel('strexp').MaxDr(2.0) == pytest.approx(np.sqrt(-np.log(1e-4)))


@pytest.mark.parametrize('name, beta', [('parabolic', 1.0), ('affine', 1.0), ('strexp', 0.4), ('strexp', 1.0), ('strexp', 2.3)])
def test_corr_model_shape_derivatives(name, beta):
    """Analytic derivatives of the shapes, compared with finite differences (also close to x=0)"""
    model = CMod.CorrModel(name)
    x = np.concatenate([np.linspace(-model.MaxDr(beta), model.MaxDr(beta), 401), [1e-3, -5e-3, 9.99e-3, 1.001e-2, 0.03]])
    x = x[np.abs(x) > 2e-6]
    g, dg, dgb = model.ShapeDerivatives(x, beta, beta_derivative=True)
    np.testing.assert_allclose(g, model.Shape(x, beta))
    h = 1e-6
    num = (model.Shape(x + h, beta) - model.Shape(x - h, beta)) / (2 * h)
    np.testing.assert_allclose(dg, num, atol=2e-7 * max(1, np.max(np.abs(num))))
    if name == 'strexp':
        num_b = (model.Shape(x, beta + h) - model.Shape(x, beta - h)) / (2 * h)
        np.testing.assert_allclose(dgb, num_b, atol=1e-7)
        # derivatives are finite at x=0
        assert np.all(np.isfinite(model.ShapeDerivatives(np.array([0.0]), beta, True)[1:]))
    else:
        assert dgb is None
        assert model.ShapeDerivatives(np.array([0.0]))[1][0] == 0


@pytest.mark.parametrize('name, beta', [('parabolic', 1.0), ('affine', 1.0), ('strexp', 1.0), ('strexp', 1.6)])
def test_corr_model_invert_roundtrip(name, beta):
    """Invert() gives displacements, in units of 1/q, from correlations of any shape, with parameters
    that can be arrays (e.g. one value per pixel)"""
    q = 4.25
    model = CMod.CorrModel(name)
    kw = {'beta': beta} if name == 'strexp' else {}
    displ = np.array([[0.0, 0.02, 0.1, 0.2], [0.3, 0.4, 0.5, np.nan]])
    displ = np.minimum(displ, 0.99 * model.MaxDr(beta) / q)
    corr = model(displ, q, **kw)
    np.testing.assert_allclose(model.Invert(corr, q, **kw), displ, atol=1e-6 / q)
    d0 = np.array([[0.9], [0.8]])
    corr = model(displ, q, d0=d0, baseline=0.05, **kw)
    np.testing.assert_allclose(model.Invert(corr, q, d0=d0, baseline=0.05, **kw), displ, atol=1e-6 / q)
    # above d0: zero displacement; NaN gives NaN
    res = model.Invert(np.array([1.0, np.nan]), q, d0=0.9, **kw)
    assert res[0] == 0 and np.isnan(res[1])


@pytest.mark.parametrize('name', ['parabolic', 'affine'])
def test_corr_model_invert_beyond_monotonic_part(name):
    """Correlations below the model at MaxDr() cannot be inverted on the monotonic part of the model: NaN"""
    model = CMod.CorrModel(name)
    c_end = model(model.MaxDr(), 1.0)
    res = model.Invert(np.array([c_end * 1.001, c_end * 0.999]), 1.0)
    assert res[0] == pytest.approx(model.MaxDr(), rel=1e-2) and res[0] < model.MaxDr() and np.isnan(res[1])


@pytest.mark.parametrize('beta', [0.4, 1.0, 1.7])
def test_invert_strexp_roundtrip(beta):
    qdr = np.array([0.0, 0.01, 0.5, 1.0, 3.0])
    g = CMod.g2m1_strexp(qdr, 1.0, d0=0.95, baseline=0.02, beta=beta)
    np.testing.assert_allclose(CMod.invert_strexp(g, d0=0.95, baseline=0.02, beta=beta), qdr, atol=1e-9)
    # above d0: zero displacement; below the baseline, or NaN: NaN
    res = CMod.invert_strexp(np.array([1.0, 0.01, np.nan]), d0=0.95, baseline=0.02, beta=beta)
    assert res[0] == 0 and np.all(np.isnan(res[1:]))


def test_validate_params():
    specs = CMod.validate_params('strexp')
    assert specs == {'d0': {'value': 1.0, 'mode': 'fixed', 'bounds': CMod.PARAM_BOUNDS['d0']},
                     'baseline': {'value': 0.0, 'mode': 'fixed', 'bounds': CMod.PARAM_BOUNDS['baseline']},
                     'beta': {'value': 1.0, 'mode': 'fixed', 'bounds': CMod.PARAM_BOUNDS['beta']}}
    specs = CMod.validate_params(CMod.CorrModel('strexp'), {'d0': 0.9, 'beta': {'mode': 'Pixel', 'bounds': [0.2, None]},
                                                        'baseline': {'value': 0.02, 'mode': 'global'}})
    assert specs['d0'] == {'value': 0.9, 'mode': 'fixed', 'bounds': CMod.PARAM_BOUNDS['d0']}
    assert specs['beta'] == {'value': 1.0, 'mode': 'pixel', 'bounds': (0.2, np.inf)}
    assert specs['baseline']['value'] == 0.02 and specs['baseline']['mode'] == 'global'
    # string specifications, as read from configuration files
    assert CMod.validate_params('strexp', "{'beta': {'mode': 'free', 'bounds': [0.5, 3]}}")['beta']['bounds'] == (0.5, 3.0)
    assert CMod.validate_params('parabolic', {'d0': '0.85'})['d0']['value'] == 0.85
    with pytest.raises(ValueError, match='not defined'):
        CMod.validate_params('parabolic', {'beta': 1.0})
    with pytest.raises(ValueError, match='Unknown mode'):
        CMod.validate_params('parabolic', {'d0': {'mode': 'shared'}})
    with pytest.raises(ValueError, match='Unknown key'):
        CMod.validate_params('parabolic', {'d0': {'val': 0.9}})
    with pytest.raises(ValueError, match='out of its bounds'):
        CMod.validate_params('strexp', {'beta': {'value': 5.0, 'mode': 'free', 'bounds': [0.2, 4]}})
    with pytest.raises(ValueError, match='min < max'):
        CMod.validate_params('strexp', {'beta': {'mode': 'free', 'bounds': [2, 1]}})
    with pytest.raises(ValueError, match='positive'):
        CMod.validate_params('strexp', {'beta': 0})


# np.trapezoid: numpy >= 2.0 (np.trapz before)
_trapezoid = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')


def test_strexp_mean_time():
    assert CMod.strexp_mean_time(2.0, 1.0) == pytest.approx(0.5)
    assert CMod.strexp_mean_time(1.0, 0.5, q=2.0) == pytest.approx(ssp.gamma(3.0) / 2.0)
    # integral of the decay
    tau = np.linspace(0, 200, 400001)
    np.testing.assert_allclose(CMod.strexp_mean_time(np.array([0.7]), np.array([0.6])),
                               _trapezoid(np.exp(-(0.7 * tau) ** 0.6), tau), rtol=1e-4)


# ---------------------------------------------------------------- Finite integrals

def test_compute_displ_multilag():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    res = CMod.compute_displ_multilag(v, np.array([1, 2]), dt=0.5)
    # element [i, j] = dt * sum(v[j+1 : j+lag+1])  (cumulative-sum difference)
    np.testing.assert_allclose(res[0, :3], 0.5 * np.array([2, 3, 4]))
    np.testing.assert_allclose(res[1, :2], 0.5 * np.array([5, 7]))
    assert np.isnan(res[0, 3]) and np.all(np.isnan(res[1, 2:]))
    # lags can be a list
    np.testing.assert_array_equal(CMod.compute_displ_multilag(v, [1, 2], dt=0.5), res)


def test_compute_displ_multilag_nan_and_invalid_lags():
    """A NaN velocity only makes NaN the integrals that include it (v[0] is in none of them); time delays must be
    positive integers"""
    v = np.array([1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0])
    res = CMod.compute_displ_multilag(v, [1, 2])
    np.testing.assert_array_equal(res[0], [1, np.nan, 1, 1, 1, 1, np.nan])
    np.testing.assert_array_equal(res[1], [np.nan, np.nan, 2, 2, 2, np.nan, np.nan])
    v[0] = np.nan
    np.testing.assert_array_equal(CMod.compute_displ_multilag(v, [1, 2]), res)
    # delays as long as the timetrace: no pairs
    assert np.all(np.isnan(CMod.compute_displ_multilag(v, [7, 9])))
    for lags in [[0, 1], [-1], [1.5], [[1, 2]]]:
        with pytest.raises(ValueError, match='positive integers'):
            CMod.compute_displ_multilag(v, lags)


def test_integral_operator_matches_compute_displ_multilag(rng):
    v = rng.uniform(0.5, 2.0, 30)
    lags = [1, 2, 5, 7]
    A = CMod.integral_operator(len(v), lags, dt=0.2)
    displ = CMod.compute_displ_multilag(v, lags, dt=0.2)
    res = (A @ v).reshape(displ.shape)
    valid = np.isfinite(displ)
    np.testing.assert_allclose(res[valid], displ[valid])
    assert np.all(res[~valid] == 0)
    with pytest.raises(ValueError):
        CMod.integral_operator(10, [0, 1])


def test_corr_from_rate(rng):
    """Forward model: the model applied to the integrals of the rate; with image times, the integrals use the
    actual time intervals (uniform times give the same result as dt)"""
    rate = rng.uniform(0.5, 2.0, 30)
    lags = [1, 2, 5]
    expected = 0.1 + 0.8 * CMod.g2m1_parab(CMod.compute_displ_multilag(rate, lags, dt=0.2), 2.0)
    params = {'d0': 0.9, 'baseline': 0.1}
    np.testing.assert_allclose(CMod.corr_from_rate(rate, lags, dt=0.2, q=2.0, params=params), expected)
    np.testing.assert_allclose(CMod.corr_from_rate(rate, lags, times=np.arange(30) * 0.2, q=2.0, params=params), expected)
    times = np.cumsum(rng.uniform(0.1, 0.5, 30))
    res = CMod.corr_from_rate(rate, lags, times=times, corr_model='strexp', params={'beta': 1.5})
    for i, lag in enumerate(lags):
        for j in [0, 7, 30 - lag - 1]:
            D = np.sum(rate[j+1:j+lag+1] * np.diff(times)[j:j+lag])
            assert res[i, j] == pytest.approx(np.exp(-D ** 1.5))
        assert np.all(np.isnan(res[i, 30 - lag:]))
    with pytest.raises(ValueError, match='one element per time'):
        CMod.corr_from_rate(rate, lags, times=times[:-1])
    with pytest.raises(ValueError, match='only fixed values'):
        CMod.corr_from_rate(rate, lags, params={'d0': {'mode': 'free'}})


def test_corr_from_rate_nan_rate_and_invalid_lags():
    """NaN rates only make NaN the correlations whose integrals include them (rate[0] is in none of them),
    with or without image times; time delays must be positive integers"""
    rate = np.full(12, 0.5)
    rate[5] = np.nan
    lags = [1, 3]
    res = CMod.corr_from_rate(rate, lags)
    for i, lag in enumerate(lags):
        for j in range(12 - lag):
            assert np.isnan(res[i, j]) == (j + 1 <= 5 <= j + lag)
        assert np.all(np.isnan(res[i, 12 - lag:]))
    rate[0] = np.nan
    np.testing.assert_array_equal(CMod.corr_from_rate(rate, lags), res)
    np.testing.assert_array_equal(CMod.corr_from_rate(rate, lags, times=np.arange(12.0)), res)
    for lags in [[0], [-2, 1]]:
        with pytest.raises(ValueError, match='positive integers'):
            CMod.corr_from_rate(rate, lags)


# ---------------------------------------------------------------- Fits at constant rate

@pytest.mark.parametrize('method, rate, offset', [('linfit', 0.7, 0.05), ('lstsq_wint', 0.7, 0.05), ('lstsq', 0.7, 0.0),
                                                  ('mean', 0.7, 0.0)])
def test_fit_rate_displ_methods(method, rate, offset):
    dt = np.array([0.1, 0.2, 0.4, 0.8, np.nan, 1.0])
    dr = rate * dt + offset
    dr[-1] = np.nan  # NaNs are ignored
    res = CMod.fit_rate_displ(dt, dr, method=method)
    assert res['rate'] == pytest.approx(rate) and res['offset'] == pytest.approx(offset, abs=1e-12)
    assert res['n'] == 4 and res['rss'] == pytest.approx(0, abs=1e-20)
    assert res['rate_err'] == pytest.approx(0, abs=1e-8)


def test_fit_rate_displ_matches_linregress_and_lstsq(rng):
    dt = rng.uniform(0.1, 2.0, 12)
    dr = 0.4 * dt + 0.1 + rng.normal(0, 0.05, 12)
    ref = stats.linregress(dt, dr)
    for method in ['linfit', 'lstsq_wint']:
        res = CMod.fit_rate_displ(dt, dr, method=method)
        assert res['rate'] == pytest.approx(ref.slope, rel=1e-12) and res['offset'] == pytest.approx(ref.intercept, rel=1e-12)
        assert res['rate_err'] == pytest.approx(ref.stderr, rel=1e-10)
        # intercept_stderr: scipy >= 1.6; before, from the standard error of the slope
        ref_offset_err = getattr(ref, 'intercept_stderr', ref.stderr * np.sqrt(np.mean(dt ** 2)))
        assert res['offset_err'] == pytest.approx(ref_offset_err, rel=1e-10)
    coeffs, rss, _, _ = np.linalg.lstsq(dt[:, None], dr, rcond=None)
    res = CMod.fit_rate_displ(dt, dr, method='lstsq')
    assert res['rate'] == pytest.approx(coeffs[0], rel=1e-12) and res['rss'] == pytest.approx(rss[0], rel=1e-10)


def test_fit_rate_displ_special_cases():
    # no data at nonzero delay
    res = CMod.fit_rate_displ([0.0, np.nan], [0.0, 1.0])
    assert np.isnan(res['rate']) and np.isnan(res['offset']) and np.isnan(res['rss'])
    # 'linfit' and 'lstsq_wint' with a single delay: the intercept is the given offset
    for method in ['linfit', 'lstsq_wint']:
        res = CMod.fit_rate_displ([0.5, 0.5], [0.4, 0.6], method=method, offset=0.1)
        assert res['rate'] == pytest.approx(0.8) and res['offset'] == 0.1 and np.isnan(res['rate_err'])
    # two points: exact fit, no error estimate
    assert np.isnan(CMod.fit_rate_displ([0.5, 1.0], [0.4, 0.6], method='linfit')['rate_err'])
    # 'mean' skips the zero delay; its error is the standard error of the mean of point-wise slopes
    res = CMod.fit_rate_displ([0.0, 1.0, 2.0], [0.0, 1.0, 3.0], method='mean')
    assert res['rate'] == pytest.approx(1.25) and res['rate_err'] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        CMod.fit_rate_displ([1.0], [1.0], method='unknown')


@pytest.mark.parametrize('method', CMod.FIT_METHODS)
def test_fit_rate_displ_empty(method):
    """No data: NaN results, with every method"""
    res = CMod.fit_rate_displ([], [], method=method)
    assert res['n'] == 0
    assert all(np.isnan(res[key]) for key in ['rate', 'offset', 'rate_err', 'offset_err', 'rss'])


@pytest.mark.parametrize('name, kw', [('parabolic', {}), ('affine', {}), ('strexp', {'beta': 0.8})])
def test_fit_rate_corr(name, kw):
    """Nonlinear fit of correlations with model(rate*dt + offset): gives back rate and offset."""
    model = CMod.CorrModel(name)
    q, rate, offset = 4.25, 0.3, 0.02
    dt = np.array([-0.4, -0.2, 0.2, 0.4, 0.8, np.nan])
    corr = model(rate * dt + offset, q, **kw)
    corr[-2] = np.nan  # NaNs are ignored
    res = CMod.fit_rate_corr(dt, corr, name, q=q, params=kw, offset=None)
    assert res['rate'] == pytest.approx(rate, rel=1e-6) and res['offset'] == pytest.approx(offset, abs=1e-7)
    assert res['rss'] < 1e-12 and res['rate_err'] < 1e-4 and res['n'] == 4
    assert res['params'] == model.GetValues(**kw) and res['params_err'] == {}
    # fixed offset (0): only the rate is fitted. Unsigned lags (|dt|)
    corr0 = model(rate * np.abs(dt), q, **kw)
    res = CMod.fit_rate_corr(np.abs(dt), corr0, model, q=q, params=kw)
    assert res['rate'] == pytest.approx(rate, rel=1e-6) and res['offset'] == 0 and np.isnan(res['offset_err'])


def test_fit_rate_corr_not_enough_data():
    # only zero delay: rate undetermined
    assert np.isnan(CMod.fit_rate_corr([0.0], [1.0])['rate'])
    # one delay: enough for the rate, not for rate and offset
    assert np.isfinite(CMod.fit_rate_corr([0.5], [0.8])['rate'])
    assert np.isnan(CMod.fit_rate_corr([0.5, 0.5], [0.8, 0.8], offset=None)['rate'])
    # two distinct delays: not enough for rate, offset and beta
    params = {'beta': {'mode': 'free'}}
    assert np.isnan(CMod.fit_rate_corr([0.1, 0.3], [0.9, 0.6], 'strexp', params=params, offset=None)['rate'])
    assert np.isfinite(CMod.fit_rate_corr([0.1, 0.3], [0.9, 0.6], 'strexp', params=params)['rate'])


@pytest.mark.parametrize('rate, beta', [(1.0, 1.5), (0.5, 0.6), (3.0, 2.5), (2.0, 1.0)])
def test_fit_rate_corr_rate_and_exponent(rate, beta):
    """Fit of rate and stretching exponent ('free' beta): exact data give them back; with noise, within a few error bars."""
    dt = np.array([0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 0.4])
    g = CMod.g2m1_strexp(rate * dt, 1.0, beta=beta)
    params = {'beta': {'mode': 'free', 'bounds': [0.2, 4]}}
    res = CMod.fit_rate_corr(dt, g, 'strexp', params=params)
    assert res['rate'] == pytest.approx(rate, rel=1e-6) and res['params']['beta'] == pytest.approx(beta, rel=1e-6)
    noisy = g + 0.01 * np.random.default_rng(3).normal(size=g.shape)
    res = CMod.fit_rate_corr(dt, noisy, 'strexp', params=params)
    assert abs(res['rate'] - rate) < 4 * res['rate_err']
    assert abs(res['params']['beta'] - beta) < 4 * res['params_err']['beta']


def test_fit_rate_corr_free_parameters_and_bounds(rng):
    """d0, baseline and beta fitted with the rate; bounds; the errors are those of scipy's least_squares"""
    dt = np.linspace(0.05, 3, 25)
    true = {'d0': 0.9, 'baseline': 0.05, 'beta': 1.7}
    corr = CMod.CorrModel('strexp')(0.4 * dt, 2.5, **true) + rng.normal(0, 0.003, dt.size)
    params = {name: {'mode': 'free', 'value': v} for name, v in [('d0', 1.0), ('baseline', 0.0), ('beta', 1.0)]}
    res = CMod.fit_rate_corr(dt, corr, 'strexp', q=2.5, params=params)

    def _resid(p):
        return CMod.g2m1_strexp(p[0] * dt, 2.5, d0=p[1], baseline=p[2], beta=p[3]) - corr
    ref = optimize.least_squares(_resid, [0.3, 1.0, 0.0, 1.0], xtol=1e-14, ftol=1e-14, gtol=1e-14)
    np.testing.assert_allclose([res['rate'], res['params']['d0'], res['params']['baseline'], res['params']['beta']], ref.x, rtol=1e-6)
    cov = np.linalg.inv(ref.jac.T @ ref.jac) * np.sum(ref.fun ** 2) / (dt.size - 4)
    np.testing.assert_allclose([res['rate_err'], res['params_err']['d0'], res['params_err']['baseline'], res['params_err']['beta']],
                               np.sqrt(np.diag(cov)), rtol=1e-4)
    # beta restricted below its true value: the best fit sits on the bound
    params['beta']['bounds'] = [0.2, 1.2]
    assert CMod.fit_rate_corr(dt, corr, 'strexp', q=2.5, params=params)['params']['beta'] == pytest.approx(1.2)
    # for a single curve, 'pixel' and 'global' are the same as 'free'
    res_px = CMod.fit_rate_corr(dt, corr, 'strexp', q=2.5, params={'beta': {'mode': 'pixel'}})
    res_free = CMod.fit_rate_corr(dt, corr, 'strexp', q=2.5, params={'beta': {'mode': 'free'}})
    assert res_px['rate'] == res_free['rate'] and res_px['params']['beta'] == res_free['params']['beta']


def test_fit_rate_corr_bounds_match_scipy(rng):
    """Parameter on its bound: the fit is the constrained minimum of scipy's least_squares (steps that are only clipped
    at the bounds can stop the fit before)"""
    dt = np.linspace(0.05, 3, 25)
    corr = CMod.CorrModel('strexp')(0.4 * dt, 2.5, d0=0.9, baseline=0.05, beta=1.7) + rng.normal(0, 0.003, dt.size)
    params = {name: {'mode': 'free', 'value': v} for name, v in [('d0', 1.0), ('baseline', 0.0), ('beta', 1.0)]}
    params['beta']['bounds'] = [0.2, 1.2]
    res = CMod.fit_rate_corr(dt, corr, 'strexp', q=2.5, params=params)

    def _resid(p):
        return CMod.g2m1_strexp(p[0] * dt, 2.5, d0=p[1], baseline=p[2], beta=p[3]) - corr
    lo, hi = [-np.inf, -np.inf, -np.inf, 0.2], [np.inf, np.inf, np.inf, 1.2]
    ref = optimize.least_squares(_resid, [0.3, 1.0, 0.0, 1.0], bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    assert res['converged']
    assert res['params']['beta'] == 1.2
    assert res['rss'] == pytest.approx(2 * ref.cost, rel=1e-9)
    np.testing.assert_allclose([res['rate'], res['params']['d0'], res['params']['baseline']], ref.x[:3], rtol=1e-6, atol=1e-8)


def test_fit_rate_corr_bounded_fits_are_minima():
    """Random fits with bounded d0, baseline and beta: restarted from their result, scipy's least_squares does not decrease
    the cost (with steps only clipped at the bounds, many of them stopped before the constrained minimum)"""
    rng = np.random.default_rng(1)
    dt = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30], dtype=float)
    model = CMod.CorrModel('strexp')
    lo, hi = np.array([-np.inf, 0.5, 0.0, 0.7]), np.array([np.inf, 1.0, 0.1, 1.5])
    params = {name: {'mode': 'free', 'value': v, 'bounds': [lo[i], hi[i]]} for i, (name, v) in enumerate([('d0', 0.9), ('baseline', 0.0),
                                                                                                         ('beta', 1.0)], start=1)}
    n_at_bounds = 0
    for _ in range(15):
        rate, beta = 10 ** rng.uniform(-1.5, -0.3), rng.uniform(0.4, 1.8)
        corr = model(rate * dt, 1.0, d0=rng.uniform(0.7, 0.95), baseline=rng.uniform(0, 0.05), beta=beta) + rng.normal(0, 0.01, dt.size)
        res = CMod.fit_rate_corr(dt, corr, 'strexp', params=params)
        p = np.array([res['rate'], res['params']['d0'], res['params']['baseline'], res['params']['beta']])

        def _resid(p):
            return model(p[0] * dt, 1.0, d0=p[1], baseline=p[2], beta=p[3]) - corr
        ref = optimize.least_squares(_resid, p, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15)
        assert res['rss'] <= 2 * ref.cost * (1 + 1e-9) + 1e-15
        n_at_bounds += np.count_nonzero((p == lo) | (p == hi))
    assert n_at_bounds > 0


def test_fits_report_non_convergence(rng, monkeypatch, caplog):
    """Fits that reach the maximum number of iterations are reported ('converged' and a warning, version 1.2)"""
    dt = np.linspace(0.05, 3, 25)
    corr = CMod.CorrModel('strexp')(0.4 * dt, 2.5, d0=0.9, beta=1.7) + rng.normal(0, 0.003, dt.size)
    params = {'beta': {'mode': 'free', 'bounds': [0.2, 3.0]}}
    lags = np.arange(1, 11)
    corr_t = CMod.corr_from_rate(np.full(30, 0.1), lags, corr_model='strexp', params={'d0': 0.9}) + rng.normal(0, 0.005, (len(lags), 30))

    def _run():
        res = CMod.fit_rate_corr(dt, corr, 'strexp', q=2.5, params=params)
        CMod.rate_timetrace(corr_t, lags, corr_model='strexp', fit_corr=True)
        CMod.rate_timetrace(corr_t, lags, corr_model='strexp', params={'d0': {'mode': 'pixel'}})
        return res
    with caplog.at_level(logging.WARNING, logger='DSH.CorrModels'):
        assert _run()['converged']
    assert len(caplog.records) == 0
    lm_core = CMod._lm_core
    monkeypatch.setattr(CMod, '_lm_core', lambda prob, vals, bounds, max_iter, ftol, xtol: lm_core(prob, vals, bounds, 1, ftol, xtol))
    with caplog.at_level(logging.WARNING, logger='DSH.CorrModels'):
        assert not _run()['converged']
    messages = [record.getMessage() for record in caplog.records]
    assert 'fit_rate_corr(): the fit of correlations did not converge' in messages
    assert any(m.startswith('rate_timetrace(): ') and m.endswith(' fits of correlations did not converge') for m in messages)
    assert any(m.startswith("Joint fit of pixel parameters ['d0'] did not converge") for m in messages)


# ---------------------------------------------------------------- Lag masks

def _ref_tune_lag_mask(try_mask, lagzero_idx, mask_opening=None, consec_only=True, max_holes=0, symm_only=False, signed_lags=False,
                       corrdata=None, generous_cutoff=0.0):
    """Per-time selection of the delays of version 1.1, with the fixes of the mask_opening loop and of symm_only
    (negative delays without a positive counterpart are removed too)"""
    temp_mask = np.array(try_mask, dtype=bool)
    if (mask_opening is not None and np.count_nonzero(try_mask) > 2):
        for cur_open_range in range(mask_opening, 2, -1):
            cur_mask_denoise = nd.binary_opening(try_mask, structure=np.ones(cur_open_range))
            if (np.count_nonzero(cur_mask_denoise) > 2):
                temp_mask = cur_mask_denoise
                break
    if consec_only:
        use_mask = np.zeros(len(temp_mask), dtype=bool)
        cur_hole = 0
        for ilag_pos in range(lagzero_idx+1, len(temp_mask)):
            if temp_mask[ilag_pos]:
                use_mask[ilag_pos] = True
                cur_hole = 0
            else:
                cur_hole += 1
            if (cur_hole > max_holes):
                break
        cur_hole = 0
        for ilag_neg in range(lagzero_idx, -1, -1):
            if temp_mask[ilag_neg]:
                use_mask[ilag_neg] = True
                cur_hole = 0
            else:
                cur_hole += 1
            if (cur_hole > max_holes):
                break
    else:
        use_mask = temp_mask
    if symm_only:
        for ilag_relpos in range(1, len(temp_mask)-lagzero_idx):
            if ilag_relpos > lagzero_idx:
                use_mask[lagzero_idx+ilag_relpos] = False
            else:
                cur_both = (use_mask[lagzero_idx+ilag_relpos] and use_mask[lagzero_idx-ilag_relpos])
                use_mask[lagzero_idx+ilag_relpos] = cur_both
                use_mask[lagzero_idx-ilag_relpos] = cur_both
        for ilag_relpos in range(len(temp_mask)-lagzero_idx, lagzero_idx+1):
            use_mask[lagzero_idx-ilag_relpos] = False
    use_mask[lagzero_idx] = signed_lags
    if (np.count_nonzero(use_mask) <= 1):
        use_mask[lagzero_idx] = True
        if corrdata is not None:
            if (lagzero_idx+1 < len(try_mask)):
                if (corrdata[lagzero_idx+1] > generous_cutoff):
                    use_mask[lagzero_idx+1] = True
            if (lagzero_idx > 0):
                if (corrdata[lagzero_idx-1] > generous_cutoff):
                    use_mask[lagzero_idx-1] = True
    return use_mask


MASK_OPTIONS = [dict(), dict(consec_only=False), dict(max_holes=2), dict(symm_only=True), dict(signed_lags=True),
                dict(mask_opening=5), dict(mask_opening=4, max_holes=1, symm_only=True)]


@pytest.mark.parametrize('lagzero_idx, n_lag', [(10, 21), (4, 15), (12, 15), (0, 8)])
@pytest.mark.parametrize('options', MASK_OPTIONS)
def test_tune_lag_mask_vectorized(rng, lagzero_idx, n_lag, options):
    """tune_lag_mask() on 3D arrays gives the per-time selection of every 1D slice"""
    corr = rng.uniform(0, 1, (5, n_lag, 40)) * np.linspace(1.4, 0.3, n_lag)[None, :, None] ** np.abs(np.arange(n_lag) - lagzero_idx)[None, :, None]
    try_mask = corr > 0.35
    res = CMod.tune_lag_mask(try_mask, lagzero_idx, corrdata=corr, generous_cutoff=0.2, axis=1, **options)
    assert res.shape == try_mask.shape and res.dtype == bool
    for p in range(corr.shape[0]):
        for t in range(corr.shape[2]):
            ref = _ref_tune_lag_mask(try_mask[p, :, t], lagzero_idx, corrdata=corr[p, :, t], generous_cutoff=0.2, **options)
            np.testing.assert_array_equal(res[p, :, t], ref)
    # 1D input, as before
    np.testing.assert_array_equal(CMod.tune_lag_mask(try_mask[0, :, 0], lagzero_idx, corrdata=corr[0, :, 0], generous_cutoff=0.2, **options),
                                  res[0, :, 0])


def test_tune_lag_mask_symm_only_removes_unpaired_delays():
    """symm_only keeps only the delays with a counterpart of opposite sign: up to version 1.1, negative delays
    without a positive counterpart were kept"""
    res = CMod.tune_lag_mask(np.ones(8, dtype=bool), 5, symm_only=True, consec_only=False)
    np.testing.assert_array_equal(np.flatnonzero(res), [3, 4, 6, 7])
    res = CMod.tune_lag_mask(np.ones(8, dtype=bool), 2, symm_only=True, consec_only=False)
    np.testing.assert_array_equal(np.flatnonzero(res), [0, 1, 3, 4])


@pytest.mark.parametrize('options', [dict(consec_only=False), dict(), dict(max_holes=2), dict(mask_opening=3, signed_lags=True)])
def test_tune_lag_mask_symm_only_more_negative_delays(rng, options):
    """symm_only with more negative than positive delays, as the reference"""
    try_mask = rng.random((15, 50)) < 0.8
    res = CMod.tune_lag_mask(try_mask, 11, symm_only=True, **options)
    for t in range(try_mask.shape[1]):
        np.testing.assert_array_equal(res[:, t], _ref_tune_lag_mask(try_mask[:, t], 11, symm_only=True, **options))
    assert not np.any(res[:8])


def test_tune_lag_mask_opening_uses_narrower_opening():
    """Up to version 1.1, mask_opening always used the widest opening, even if it left fewer than 3 delays"""
    try_mask = np.array([0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0], dtype=bool)
    res = CMod.tune_lag_mask(try_mask, 6, mask_opening=5, consec_only=False)
    # opening of width 5 keeps 5 delays; width 4 is not needed
    np.testing.assert_array_equal(np.flatnonzero(res), [1, 2, 3, 4, 5])
    try_mask = np.array([0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0], dtype=bool)
    res = CMod.tune_lag_mask(try_mask, 5, mask_opening=5, consec_only=False)
    # width 5 removes everything, width 4 too, width 3 keeps both domains
    np.testing.assert_array_equal(np.flatnonzero(res), [2, 3, 4, 6, 7, 8])


# ---------------------------------------------------------------- Time-resolved, quasi-stationary analysis

def test_signed_timetrace():
    corr = np.arange(2 * 6, dtype=float).reshape(2, 6) + 0.5   # [lag, time], lags 3 and 1 (unsorted)
    lags = [3, 1]
    res, lag_list, lag_flip, delays = CMod.signed_timetrace(corr, lags, dt=0.5)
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
    _, _, _, delays = CMod.signed_timetrace(corr, lags, times=times)
    np.testing.assert_allclose(delays[3, :5], np.diff(times))
    np.testing.assert_allclose(delays[1, 1:], np.diff(times))
    # several timetraces at once: [pixel, lag, time]
    stack = np.stack([corr, 2 * corr, 3 * corr])
    res3 = CMod.signed_timetrace(stack, lags, dt=0.5)[0]
    for p in range(3):
        np.testing.assert_array_equal(res3[p], CMod.signed_timetrace(stack[p], lags, dt=0.5)[0])
    with pytest.raises(ValueError):
        CMod.signed_timetrace(corr, [1, 2, 3])


def _ref_rate_timetrace(corr, lags, dt=1.0, corr_model='parabolic', q=1.0, values=None, signed_lags=False, symm_only=False,
                        consec_only=True, max_holes=0, mask_opening=None, conservative_cutoff=0.3, generous_cutoff=0.15,
                        method='lstsq', fit_corr=False, fit_yrange=None):
    """Reference: per-time loop of version 1.1 (correlations [lag, time], fixed parameters), with the changes of version 1.2:
    the mask_opening fix, inversion by CorrModel, the offset of 'lstsq_wint' as for 'linfit', no offset fallback for
    times without data, and the zero delay set to d0"""
    model = CMod.CorrModel(corr_model)
    values = model.GetValues(**({} if values is None else values))
    corr, lags, lag_flip, delays = CMod.signed_timetrace(corr, lags, dt=dt)
    corr[~np.isfinite(delays)] = np.nan
    lags = np.asarray(lags)
    zero_lidx = int(np.flatnonzero(lags == 0)[0])
    corr[zero_lidx] = values['d0']
    corr[corr == 0] = np.nan
    lagsign = np.where(lag_flip, -1.0, 1.0)
    n_t = corr.shape[1]
    rate, interc = np.full(n_t, np.nan), np.full(n_t, np.nan)
    use_mask = np.zeros(corr.shape, dtype=bool)
    fit_offset = method in ['linfit', 'lstsq_wint']
    for tidx in range(n_t):
        cur_corr = corr[:, tidx]
        cur_mask = _ref_tune_lag_mask(cur_corr > conservative_cutoff, zero_lidx, mask_opening, consec_only, max_holes, symm_only,
                                      signed_lags, corrdata=cur_corr, generous_cutoff=generous_cutoff)
        if fit_corr:
            cur_y = cur_corr
        else:
            cur_y = np.full(cur_corr.shape, np.nan)
            cur_y[cur_mask] = model.Invert(cur_corr[cur_mask], q, **values)
        cur_mask &= CMod._in_yrange(cur_y, fit_yrange)
        use_mask[:, tidx] = cur_mask
        cur_dt = delays[cur_mask, tidx] * (lagsign[cur_mask] if signed_lags else 1.0)
        cur_y = cur_y[cur_mask]
        finite_prev = interc[:tidx][np.isfinite(interc[:tidx])]
        prev_mean = np.mean(finite_prev) if len(finite_prev) > 0 else 0.0
        if np.count_nonzero(cur_dt) == 0:
            continue
        if fit_corr:
            fallback = fit_offset and CMod._all_equal(cur_dt)
            fix_offset = prev_mean if fallback else (None if fit_offset else 0.0)

            def _resid(p):
                return model(p[0] * cur_dt + (p[1] if fix_offset is None else fix_offset), q, **values) - cur_y
            n_par = 1 if fix_offset is not None else 2
            if len(np.unique(cur_dt)) < n_par:
                interc[tidx] = np.nan if fix_offset is None else fix_offset
                continue
            grid = (model.MaxDr(values.get('beta', 1.0)) / (q * np.min(np.abs(cur_dt[cur_dt != 0])))) * np.logspace(-4, 0, 40)
            sse = [np.sum(np.square(model(g * cur_dt + (0.0 if fix_offset is None else fix_offset), q, **values) - cur_y)) for g in grid]
            p0 = [grid[np.argmin(sse)]] + ([0.0] if fix_offset is None else [])
            popt = optimize.least_squares(_resid, p0, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15).x
            cur_rate = popt[0]
            cur_off = popt[1] if fix_offset is None else fix_offset
            if cur_rate < 0 and (fix_offset is None or fix_offset == 0):
                cur_rate, cur_off = -cur_rate, -cur_off
            rate[tidx], interc[tidx] = cur_rate, cur_off
        else:
            cur_dr = cur_y * (lagsign[cur_mask] if signed_lags else 1.0)
            if method == 'lstsq':
                rate[tidx], interc[tidx] = np.linalg.lstsq(cur_dt[:, None], cur_dr, rcond=None)[0][0], 0.0
            elif method == 'mean':
                nz = cur_dt != 0
                rate[tidx], interc[tidx] = np.mean(cur_dr[nz] / cur_dt[nz]), 0.0
            elif CMod._all_equal(cur_dt):
                rate[tidx], interc[tidx] = (np.mean(cur_dr) - prev_mean) / np.mean(cur_dt), prev_mean
            else:
                res = stats.linregress(cur_dt, cur_dr)
                rate[tidx], interc[tidx] = res.slope, res.intercept
    return rate, interc, use_mask


def _noisy_timetrace(rng, corr_model='parabolic', q=1.0, n_t=120, lags=None, values=None, noise=0.02, base_rate=0.08):
    lags = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]) if lags is None else lags
    rate = base_rate * (1 + 0.5 * np.sin(np.arange(n_t) / 9.0)) * (1 + 0.3 * rng.random(n_t))
    corr = CMod.corr_from_rate(rate, lags, corr_model=corr_model, q=q, params=values)
    return corr + rng.normal(0, noise, corr.shape), lags, rate


REF_OPTIONS = [dict(), dict(signed_lags=True), dict(symm_only=True), dict(consec_only=False), dict(max_holes=1),
               dict(mask_opening=4), dict(fit_yrange=[0.5, 3.0]), dict(conservative_cutoff=0.6, generous_cutoff=0.4),
               dict(conservative_cutoff=0.85, generous_cutoff=0.5, symm_only=True)]


@pytest.mark.parametrize('method', ['lstsq', 'linfit', 'lstsq_wint', 'mean'])
@pytest.mark.parametrize('options', REF_OPTIONS)
def test_rate_timetrace_matches_reference(rng, method, options):
    """Vectorized analysis = per-time reference (inversion of correlations and linear fits)"""
    corr, lags, _ = _noisy_timetrace(rng, values={'d0': 0.95, 'baseline': 0.02})
    values = {'d0': 0.95, 'baseline': 0.02}
    res = CMod.rate_timetrace(corr, lags, dt=0.5, params=values, method=method, full_output=True, **options)
    ref_rate, ref_offset, ref_mask = _ref_rate_timetrace(corr, lags, dt=0.5, values=values, method=method, **options)
    np.testing.assert_array_equal(res['mask'], ref_mask)
    np.testing.assert_allclose(res['rate'], ref_rate, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(res['offset'], ref_offset, rtol=1e-10, atol=1e-12)
    assert np.count_nonzero(np.isnan(res['rate'])) == np.count_nonzero(np.isnan(ref_rate))


@pytest.mark.parametrize('method', ['lstsq', 'linfit'])
@pytest.mark.parametrize('corr_model, values', [('parabolic', {}), ('strexp', {'beta': 1.3, 'd0': 0.9})])
@pytest.mark.parametrize('options', [dict(), dict(signed_lags=True), dict(symm_only=True), dict(fit_yrange=[0.4, 0.95])])
def test_rate_timetrace_fit_corr_matches_reference(rng, method, corr_model, values, options):
    """Vectorized nonlinear fits of correlations = per-time reference fits (scipy), to the tolerance of the fits"""
    corr, lags, _ = _noisy_timetrace(rng, corr_model=corr_model, values=values, n_t=60, noise=0.01)
    res = CMod.rate_timetrace(corr, lags, corr_model=corr_model, params=values, method=method, fit_corr=True, full_output=True, **options)
    ref_rate, ref_offset, ref_mask = _ref_rate_timetrace(corr, lags, corr_model=corr_model, values=values, method=method,
                                                         fit_corr=True, **options)
    np.testing.assert_array_equal(res['mask'], ref_mask)
    np.testing.assert_array_equal(np.isnan(res['rate']), np.isnan(ref_rate))
    # The fits are compared by their sums of squared residuals: where the minimum is flat (rates close to 0, with
    # correlations above d0) or where there are several minima (the parabolic model has secondary maxima), the
    # reference stops at a point that depends on the version of scipy. The vectorized fit must not be worse
    signed = options.get('signed_lags', False)
    cost = _corr_fit_cost(corr, lags, res['mask'], res['rate'], res['offset'], corr_model, values, signed)
    ref_cost = _corr_fit_cost(corr, lags, ref_mask, ref_rate, ref_offset, corr_model, values, signed)
    fitted = np.isfinite(ref_rate)
    assert np.all(cost[fitted] <= ref_cost[fitted] * (1 + 1e-6) + 1e-12)
    # ... and it is the same minimum at almost all times
    same = np.isclose(res['rate'], ref_rate, rtol=1e-5, atol=1e-6) & np.isclose(res['offset'], ref_offset, rtol=1e-4, atol=1e-5)
    assert np.count_nonzero(same[fitted]) >= 0.9 * np.count_nonzero(fitted)


def _corr_fit_cost(corr, lags, mask, rate, offset, corr_model, values, signed_lags):
    """Sum of squared residuals at each time of the fits of correlations [lag, time] with model(rate*tau + offset),
    on the delays of mask [signed delay, time] (as in _ref_rate_timetrace: the zero delay has the value d0)"""
    model = CMod.CorrModel(corr_model)
    vals = model.GetValues(**values)
    sc, slags, lag_flip, delays = CMod.signed_timetrace(corr, lags)
    sc[np.asarray(slags) == 0] = vals['d0']
    x = delays * (np.where(lag_flip, -1.0, 1.0)[:, None] if signed_lags else 1.0)
    with np.errstate(invalid='ignore'):
        pred = model(np.nan_to_num(rate)[None, :] * np.where(mask, x, 0.0) + np.nan_to_num(offset)[None, :], 1.0, **vals)
    return np.sum(np.where(mask, np.square(pred - sc), 0.0), axis=0)


LAGS = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20])


@pytest.mark.parametrize('corr_model, beta, q, rate', [('parabolic', 1.0, 4.25, 0.3), ('affine', 1.0, 4.25, 0.2),
                                                       ('strexp', 1.0, 1.0, 1.5), ('strexp', 1.5, 1.0, 0.8)])
@pytest.mark.parametrize('fit_corr', [False, True])
def test_rate_timetrace_constant_rate(corr_model, beta, q, rate, fit_corr):
    dt = 0.1
    params = {'beta': beta} if corr_model == 'strexp' else {}
    corr = CMod.CorrModel(corr_model)(CMod.compute_displ_multilag(np.full(60, rate), LAGS, dt), q, **params)
    res = CMod.rate_timetrace(corr, LAGS, dt, corr_model=corr_model, q=q, params=params, method='lstsq', fit_corr=fit_corr,
                            full_output=True)
    np.testing.assert_allclose(res['rate'], rate, rtol=1e-6)
    assert res['mask'].shape == (2 * len(LAGS) + 1, 60) and res['mask'].dtype == bool
    assert res['delays'].shape == res['mask'].shape and len(res['lags']) == len(res['lag_flip']) == 2 * len(LAGS) + 1
    assert set(res['params']) == set(CMod.CorrModel(corr_model).params) and res['params_err'] == {}
    for key in ['offset', 'rate_err', 'offset_err', 'rss']:
        assert res[key].shape == (60,)


def test_rate_timetrace_signed_input_and_times():
    """[lag, time] input, the same data arranged by signed_timetrace(), and uniform times give the same rates."""
    dt, t = 0.1, np.arange(200) * 0.1
    rate = 1.0 + 0.3 * np.sin(t / 4)
    corr = CMod.g2m1_strexp(CMod.compute_displ_multilag(rate, LAGS, dt), 1.0)
    kw = dict(corr_model='strexp', method='linfit', symm_only=True)
    res = CMod.rate_timetrace(corr, LAGS, dt, **kw)
    signed, lag_list, lag_flip, _ = CMod.signed_timetrace(corr, LAGS)
    np.testing.assert_allclose(CMod.rate_timetrace(signed, lag_list, dt, lag_flip=lag_flip, **kw), res)
    np.testing.assert_allclose(CMod.rate_timetrace(corr, LAGS, times=t, **kw), res, rtol=1e-10)
    # slowly varying rate: quasi-stationary fits follow it
    np.testing.assert_allclose(res[5:-5], rate[5:-5], rtol=0.03)
    # without zero delay (inserted after the negative delays) and without negative delays (one-sided fits)
    keep = np.asarray(lag_list) != 0
    np.testing.assert_allclose(CMod.rate_timetrace(signed[keep], np.asarray(lag_list)[keep], dt, lag_flip=np.asarray(lag_flip)[keep], **kw), res)
    pos = ~np.asarray(lag_flip)
    one_sided = CMod.rate_timetrace(signed[pos], np.asarray(lag_list)[pos], dt, lag_flip=np.zeros(pos.sum(), bool), corr_model='strexp')
    np.testing.assert_allclose(one_sided[:-20], rate[:-20], rtol=0.05)
    with pytest.raises(ValueError):
        CMod.rate_timetrace(signed, lag_list, dt, lag_flip=lag_flip, times=t)
    with pytest.raises(ValueError):
        CMod.rate_timetrace(corr, LAGS, dt, method='mean', fit_corr=True)
    with pytest.raises(ValueError, match='fit_corr=True'):
        CMod.rate_timetrace(corr, LAGS, dt, corr_model='strexp', params={'beta': {'mode': 'free'}})
    with pytest.raises(ValueError):
        CMod.rate_timetrace(corr[0], LAGS, dt)


def test_rate_timetrace_nonuniform_times(rng):
    times = np.cumsum(rng.uniform(0.05, 0.15, 100))
    rate = 2.0
    lags = np.array([1, 2, 3, 5, 8])
    corr = np.full((len(lags), len(times)), np.nan)
    for i, lag in enumerate(lags):
        corr[i, :-lag] = np.exp(-rate * (times[lag:] - times[:-lag]))
    np.testing.assert_allclose(CMod.rate_timetrace(corr, lags, times=times, corr_model='strexp'), rate, rtol=1e-6)


@pytest.mark.parametrize('fit_corr, method', [(False, 'linfit'), (False, 'lstsq'), (True, 'lstsq'), (True, 'linfit')])
def test_rate_timetrace_pixels_at_once(rng, fit_corr, method):
    """[pixel, lag, time] input gives the results of every [lag, time] timetrace"""
    stack = np.stack([_noisy_timetrace(rng, n_t=50)[0] for _ in range(4)])
    kw = dict(dt=0.2, method=method, fit_corr=fit_corr, symm_only=True, full_output=True)
    res = CMod.rate_timetrace(stack, LAGS, **kw)
    assert res['rate'].shape == (4, 50) and res['mask'].shape == (4, 2 * len(LAGS) + 1, 50)
    for p in range(4):
        cur = CMod.rate_timetrace(stack[p], LAGS, **kw)
        for key in ['rate', 'offset', 'rate_err', 'rss', 'mask']:
            np.testing.assert_allclose(res[key][p], cur[key], rtol=1e-9, atol=1e-14)


def test_rate_timetrace_free_parameter(rng):
    """'free' beta: fitted at every time, with the rate"""
    n_t = 80
    rate = np.full(n_t, 0.1)
    beta_true = 0.8 + 0.6 * (np.arange(n_t) > 40)
    lags = np.arange(1, 31)
    corr = np.full((len(lags), n_t), np.nan)
    for i, lag in enumerate(lags):
        corr[i, :-lag] = np.exp(-(0.1 * lag) ** beta_true[:-lag])
    params = {'beta': {'mode': 'free', 'bounds': [0.2, 3]}}
    res = CMod.rate_timetrace(corr, lags, corr_model='strexp', params=params, fit_corr=True, symm_only=False, consec_only=True,
                            conservative_cutoff=0.05, full_output=True)
    # times whose delays (both signs, up to 30) all have the same beta
    sel = np.r_[0:10, 72:78]
    np.testing.assert_allclose(res['params']['beta'][sel], beta_true[sel], rtol=1e-4)
    np.testing.assert_allclose(res['rate'][sel], rate[sel], rtol=1e-4)
    assert res['params']['beta'].shape == (n_t,) and res['params_err']['beta'].shape == (n_t,)


def _joint_reference(corr, mask, x, model, q, local_offset, pixel_names, glob_names, fixed, init_rate):
    """Joint least-squares fit with scipy: one rate (and offset) per pixel and time, pixel and global parameters"""
    n_px, n_lag, n_t = corr.shape
    kl = 1 + local_offset
    n_loc = n_px * n_t * kl

    def _unpack(p):
        loc = p[:n_loc].reshape(n_px, n_t, kl)
        pix = p[n_loc:n_loc + n_px * len(pixel_names)].reshape(n_px, len(pixel_names))
        glo = p[n_loc + n_px * len(pixel_names):]
        return loc, pix, glo

    def _resid(p):
        loc, pix, glo = _unpack(p)
        res = []
        for ip in range(n_px):
            vals = dict(fixed)
            vals.update({name: pix[ip, j] for j, name in enumerate(pixel_names)})
            vals.update({name: glo[j] for j, name in enumerate(glob_names)})
            D = loc[ip, :, 0][None] * x + (loc[ip, :, 1][None] if local_offset else 0.0)
            res.append(np.where(mask[ip], model(D, q, **vals) - corr[ip], 0.0).ravel())
        return np.concatenate(res)

    p0 = np.concatenate([np.stack([init_rate] + ([np.zeros_like(init_rate)] if local_offset else []), axis=-1).ravel(),
                         np.full(n_px * len(pixel_names), 1.0), np.full(len(glob_names), 1.0)])
    sol = optimize.least_squares(_resid, p0, xtol=1e-15, ftol=1e-15, gtol=1e-15, method='trf')
    return _unpack(sol.x)


@pytest.mark.parametrize('glob', [False, True])
def test_rate_timetrace_pixel_and_global_parameters(rng, glob):
    """'pixel' d0 (and 'global' beta): joint fit of all times (and pixels) = scipy's least_squares on the same data"""
    n_px, n_t = 3, 25
    lags = np.array([1, 2, 3, 4, 6, 8])
    d0 = np.array([0.92, 0.85, 0.97])
    stack = np.stack([_noisy_timetrace(rng, 'strexp', n_t=n_t, lags=lags, values={'d0': d0[p], 'beta': 1.3}, noise=0.005, base_rate=0.15)[0]
                      for p in range(n_px)])
    params = {'d0': {'mode': 'pixel'}, 'beta': {'mode': 'global'} if glob else 1.3}
    res = CMod.rate_timetrace(stack, lags, corr_model='strexp', params=params, method='lstsq', fit_corr=True, consec_only=False,
                            conservative_cutoff=0.2, full_output=True)
    assert res['params']['d0'].shape == (n_px,) and res['params_err']['d0'].shape == (n_px,)
    np.testing.assert_allclose(res['params']['d0'], d0, atol=0.02)
    # reference: same data (the mask of the fits, without zero delay)
    mask = res['mask'].copy()
    zero = int(np.flatnonzero(np.asarray(res['lags']) == 0)[0])
    mask[:, zero] = False
    signed = CMod.signed_timetrace(stack, lags)[0]
    model = CMod.CorrModel('strexp')
    loc, pix, glo = _joint_reference(signed, mask, res['delays'], model, 1.0, False, ['d0'], ['beta'] if glob else [],
                                     {'baseline': 0.0} if glob else {'baseline': 0.0, 'beta': 1.3}, np.full((n_px, n_t), 0.15))
    np.testing.assert_allclose(res['params']['d0'], pix[:, 0], rtol=1e-6)
    if glob:
        assert isinstance(res['params']['beta'], float) and isinstance(res['params_err']['beta'], float)
        assert res['params']['beta'] == pytest.approx(glo[0], rel=1e-6)
        assert res['params']['beta'] == pytest.approx(1.3, abs=0.05)
    # with fit_corr, rates fitted with the shared parameters fixed are the rates of the joint fit
    np.testing.assert_allclose(res['rate'], loc[..., 0], rtol=1e-5)
    # one timetrace: 'pixel' parameters are floats
    single = CMod.rate_timetrace(stack[0], lags, corr_model='strexp', params=params, method='lstsq', fit_corr=True, consec_only=False,
                               conservative_cutoff=0.2, full_output=True)
    assert np.ndim(single['params']['d0']) == 0
    # displacements (fit_corr=False) inverted with the shared parameters
    res_dr = CMod.rate_timetrace(stack, lags, corr_model='strexp', params=params, method='lstsq', fit_corr=False, consec_only=False,
                               conservative_cutoff=0.2, full_output=True)
    np.testing.assert_allclose(res_dr['params']['d0'], res['params']['d0'])
    assert np.nanmedian(np.abs(res_dr['rate'] / res['rate'] - 1)) < 0.02


def test_rate_timetrace_initial_d0_below_data():
    """d0 fitted from an initial value below the correlations: the rates do not stay at 0, where the models are flat
    (inverted with that value, the correlations give no positive rate to start from)"""
    lags = np.arange(1, 11)
    corr = CMod.corr_from_rate(np.full(40, 0.1), lags, corr_model='strexp', params={'d0': 0.8})
    res = CMod.rate_timetrace(corr, lags, corr_model='strexp', params={'d0': {'mode': 'free', 'value': 0.25, 'bounds': [0, 1]}},
                              fit_corr=True, full_output=True)
    np.testing.assert_allclose(res['rate'], 0.1, rtol=1e-6)
    np.testing.assert_allclose(res['params']['d0'], 0.8, rtol=1e-6)
    res = CMod.fit_rate_corr(np.arange(1.0, 10.0), corr[:9, 0], 'strexp', params={'d0': {'mode': 'free', 'value': 0.25}})
    assert res['rate'] == pytest.approx(0.1, rel=1e-6) and res['params']['d0'] == pytest.approx(0.8, rel=1e-6)
    # joint fits of 'pixel' d0, also for a flow (the 'parabolic' model is flat at rest)
    res = CMod.rate_timetrace(corr, lags, corr_model='strexp', params={'d0': {'mode': 'pixel', 'value': 0.25}}, consec_only=False,
                              full_output=True)
    assert res['params']['d0'] == pytest.approx(0.8, rel=1e-6)
    corr = CMod.corr_from_rate(np.full(40, 0.3), lags, corr_model='parabolic', params={'d0': 0.8})
    res = CMod.rate_timetrace(corr, lags, corr_model='parabolic', params={'d0': {'mode': 'pixel', 'value': 0.3}}, consec_only=False,
                              conservative_cutoff=0.2, full_output=True)
    assert res['params']['d0'] == pytest.approx(0.8, rel=1e-6)
    np.testing.assert_allclose(res['rate'], 0.3, rtol=1e-6)


@pytest.mark.parametrize('corr_model, rate', [('parabolic', 0.25), ('affine', 0.2)])
def test_rate_timetrace_pixel_parameter_with_sample_at_rest(corr_model, rate):
    """'pixel' d0 of a sample at rest for one third of the time: the joint fit reaches the minimum of the cost (the rates
    at rest, where the model is flat, can stop it)"""
    rng = np.random.default_rng(0)
    n_t, lags = 60, np.arange(1, 11)
    rates = np.where(np.arange(n_t) < 20, 0.0, rate)
    corr = CMod.corr_from_rate(rates, lags, corr_model=corr_model, params={'d0': 0.9}) + rng.normal(0, 0.005, (len(lags), n_t))
    res = CMod.rate_timetrace(corr, lags, corr_model=corr_model, params={'d0': {'mode': 'pixel', 'value': 0.95}}, method='lstsq',
                              fit_corr=True, full_output=True)
    # restarted from the result, scipy's least_squares (same data, without zero delay) does not move
    mask = res['mask'].copy()
    mask[np.asarray(res['lags']) == 0] = False
    signed = CMod.signed_timetrace(corr, lags)[0]
    model = CMod.CorrModel(corr_model)

    def _resid(p):
        return np.where(mask, model(p[:-1] * res['delays'], d0=p[-1]) - signed, 0.0).ravel()
    p0 = np.append(res['rate'], res['params']['d0'])
    ref = optimize.least_squares(_resid, p0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    assert res['params']['d0'] == pytest.approx(ref.x[-1], abs=1e-6)
    assert np.sum(_resid(p0) ** 2) == pytest.approx(2 * ref.cost, rel=1e-9)
    assert res['params']['d0'] == pytest.approx(0.9, abs=0.01)


@pytest.mark.parametrize('method', ['lstsq', 'linfit'])
def test_rate_timetrace_free_d0_signed_lags(method):
    """'free' d0 with signed_lags: the artificial correlation at zero delay (the initial value of d0) is not fitted
    (it would bias d0 and the rate)"""
    lags = np.arange(1, 16)
    corr = CMod.corr_from_rate(np.full(80, 0.1), lags, corr_model='strexp', params={'d0': 0.8})
    res = CMod.rate_timetrace(corr, lags, corr_model='strexp', params={'d0': {'mode': 'free', 'bounds': [0.1, 1.5]}}, fit_corr=True,
                              signed_lags=True, method=method, conservative_cutoff=0.1, full_output=True)
    assert not np.any(res['mask'][np.asarray(res['lags']) == 0])
    # times with delays of both signs (with positive delays only, d0 and offset are degenerate for 'linfit' and beta=1)
    np.testing.assert_allclose(res['params']['d0'][15:60], 0.8, rtol=1e-6)
    np.testing.assert_allclose(res['rate'][15:60], 0.1, rtol=1e-6)


@pytest.mark.parametrize('fit_corr', [True, False])
def test_rate_timetrace_zero_delay_has_estimated_d0(fit_corr):
    """With signed_lags, the artificial correlation at zero delay is the estimated 'pixel' d0, not its initial value"""
    lags = np.arange(1, 16)
    corr = CMod.corr_from_rate(np.full(80, 0.1), lags, corr_model='strexp', params={'d0': 0.8})
    res = CMod.rate_timetrace(corr, lags, corr_model='strexp', params={'d0': {'mode': 'pixel', 'value': 0.5}}, fit_corr=fit_corr,
                              signed_lags=True, method='linfit', conservative_cutoff=0.1, full_output=True)
    assert res['params']['d0'] == pytest.approx(0.8, rel=1e-6)
    np.testing.assert_allclose(res['rate'][:60], 0.1, rtol=1e-5)
    np.testing.assert_allclose(res['offset'][:60], 0.0, atol=1e-6)


def test_rate_timetrace_free_d0_too_few_delays():
    """'free' d0, and one delay (of each sign) above the cutoff: no fit (the artificial correlation at zero delay, the initial
    value of d0, is not a measurement)"""
    lags = np.arange(1, 11)
    corr = CMod.corr_from_rate(np.full(40, 1.2), lags, corr_model='strexp', params={'d0': 0.8})
    res = CMod.rate_timetrace(corr, lags, corr_model='strexp', params={'d0': {'mode': 'free', 'bounds': [0.1, 1.5]}}, fit_corr=True,
                              full_output=True)
    assert np.all(np.isnan(res['rate'])) and np.all(np.isnan(res['params']['d0']))
    # d0 fixed: the artificial correlation is d0, and the rate is that of the delay
    res = CMod.rate_timetrace(corr, lags, corr_model='strexp', params={'d0': 0.8}, fit_corr=True, full_output=True)
    np.testing.assert_allclose(res['rate'], 1.2, rtol=1e-6)


def test_rate_timetrace_lag_mask_does_not_depend_on_initial_d0():
    """The delays fitted do not depend on the initial value of 'pixel' d0 (the artificial correlation at zero delay, that
    value, is not compared with the cutoffs)"""
    lags = np.arange(1, 11)
    corr = CMod.corr_from_rate(np.full(40, 0.1), lags, corr_model='strexp', params={'d0': 0.8})
    ref = CMod.rate_timetrace(corr, lags, corr_model='strexp', params={'d0': 0.8}, full_output=True)
    for value in [1.0, 0.25]:
        res = CMod.rate_timetrace(corr, lags, corr_model='strexp', params={'d0': {'mode': 'pixel', 'value': value}}, full_output=True)
        np.testing.assert_array_equal(res['mask'], ref['mask'])
        assert res['params']['d0'] == pytest.approx(0.8, rel=1e-6)


@pytest.mark.parametrize('fit_corr, method', [(False, 'lstsq'), (False, 'linfit'), (True, 'lstsq')])
def test_rate_timetrace_errors_without_artificial_point(rng, fit_corr, method):
    """The artificial correlation at zero delay is not counted in the degrees of freedom of the errors (up to version 1.1,
    'linfit' counted it)"""
    lags = np.arange(1, 5)
    corr = CMod.corr_from_rate(np.full(40, 0.1), lags, corr_model='strexp') + rng.normal(0, 0.01, (len(lags), 40))
    res = CMod.rate_timetrace(corr, lags, corr_model='strexp', fit_corr=fit_corr, method=method, signed_lags=True, symm_only=True,
                              full_output=True)
    signed = CMod.signed_timetrace(corr, lags)[0]
    sign = np.where(np.asarray(res['lag_flip']), -1.0, 1.0)
    zero = np.asarray(res['lags']) == 0
    model = CMod.CorrModel('strexp')
    for t in [10, 20, 30]:
        assert np.all(res['mask'][zero, t])
        m = res['mask'][:, t] & ~zero      # measurements
        x = sign[m] * res['delays'][m, t]
        if fit_corr:
            expected = CMod.fit_rate_corr(np.abs(x), signed[m, t], 'strexp')['rate_err']
        elif method == 'lstsq':
            expected = CMod.fit_rate_displ(x, sign[m] * model.Invert(signed[m, t]), method='lstsq')['rate_err']
        else:
            # the zero delay (displacement 0) is fitted with the measurements, but it is not a degree of freedom
            n = np.count_nonzero(m) + 1
            ref = CMod.fit_rate_displ(np.append(x, 0.0), np.append(sign[m] * model.Invert(signed[m, t]), 0.0), method='linfit')
            expected = ref['rate_err'] * np.sqrt((n - 2) / (n - 3))
        assert res['rate_err'][t] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------- All times at once: regularized fits

def _peaked_rate(t, base=0.2, amp=2.0, t0=30.0, width=1.0):
    return base + amp * np.exp(-0.5 * ((t - t0) / width) ** 2)


LAGS_LONG = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50])


def test_fit_rate_integrals_exact_data():
    dt = 0.2
    t = np.arange(300) * dt
    rate = _peaked_rate(t)
    displ = CMod.compute_displ_multilag(rate, LAGS_LONG, dt)
    res, info = CMod.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=1e-6, full_output=True)
    # rate[0] does not enter any integral; the end is less constrained
    np.testing.assert_allclose(res[1:-1], rate[1:-1], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(info['displ_fit'][np.isfinite(displ)], displ[np.isfinite(displ)], rtol=1e-3, atol=1e-4)
    # without the nonnegativity constraint: same result
    np.testing.assert_allclose(CMod.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=1e-6, nonneg=False)[1:-1], rate[1:-1],
                               rtol=2e-3, atol=2e-3)
    # weights=0 removes data: with only the first lag, the result is the same as with all lags (exact data)
    weights = np.zeros_like(displ)
    weights[0] = 1
    np.testing.assert_allclose(CMod.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=1e-6, weights=weights)[1:-1], rate[1:-1],
                               rtol=2e-3, atol=2e-3)


def test_fit_rate_integrals_regularization_smooths(rng):
    dt = 0.2
    rate = _peaked_rate(np.arange(300) * dt)
    displ = CMod.compute_displ_multilag(rate, LAGS_LONG, dt) + rng.normal(0, 0.02, (len(LAGS_LONG), 300))
    rough = [CMod.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=reg, full_output=True)[1]['roughness'] for reg in [1e-4, 1e-2, 1]]
    assert rough[0] > rough[1] > rough[2]
    with pytest.raises(ValueError):
        CMod.fit_rate_integrals(displ, LAGS_LONG, dt, reg_param=-1)
    with pytest.raises(ValueError):
        CMod.fit_rate_integrals(displ, LAGS_LONG, dt, reg_order=3)
    with pytest.raises(ValueError):
        CMod.fit_rate_integrals(displ[:3], LAGS_LONG, dt)


@pytest.mark.parametrize('fit_corr', [False, True])
def test_fit_rate_regularized_beats_quasi_stationary(rng, fit_corr):
    """A peak of the rate shorter than the correlation time: the quasi-stationary fit (rate_timetrace())
    smears it, the regularized fit of all times follows it."""
    dt = 0.2
    t = np.arange(300) * dt
    rate = _peaked_rate(t)
    corr = CMod.g2m1_strexp(CMod.compute_displ_multilag(rate, LAGS_LONG, dt), 1.0) + rng.normal(0, 0.02, (len(LAGS_LONG), 300))
    res, info = CMod.fit_rate_regularized(corr, LAGS_LONG, dt, corr_model='strexp', reg_param=1e-2, fit_corr=fit_corr, full_output=True)
    peak = slice(int(26 / dt), int(34 / dt))
    err_reg = np.median(np.abs(res[peak] / rate[peak] - 1))
    qs = CMod.rate_timetrace(corr, LAGS_LONG, dt, corr_model='strexp', symm_only=True)
    err_qs = np.median(np.abs(qs[peak] / rate[peak] - 1))
    assert err_reg < 0.04 and err_reg < err_qs / 2
    assert info['success'] and info['chi2'] < 2 * 0.02 ** 2
    assert info['corr_fit'].shape == corr.shape and info['mask'].shape == corr.shape


def test_fit_rate_regularized_flow_with_q(rng):
    """Parabolic flow: the rate is a velocity, in units of 1/q per unit time; d0 and baseline"""
    q, dt = 4.25, 0.1
    v = 0.3 + 0.2 * np.exp(-0.5 * ((np.arange(200) * dt - 10) / 2) ** 2)
    params = {'d0': 0.9, 'baseline': 0.05}
    corr = CMod.g2m1_parab(CMod.compute_displ_multilag(v, LAGS, dt), q, **params) + rng.normal(0, 0.01, (len(LAGS), 200))
    for fit_corr in [False, True]:
        res = CMod.fit_rate_regularized(corr, LAGS, dt, corr_model='parabolic', q=q, params=params, reg_param=1e-2, fit_corr=fit_corr)
        assert np.median(np.abs(res[5:-5] / v[5:-5] - 1)) < 0.03
    with pytest.raises(ValueError, match='only fixed values'):
        CMod.fit_rate_regularized(corr, LAGS, dt, params={'d0': {'mode': 'pixel'}})


def test_fit_rate_regularized_guess_and_range(rng):
    dt = 0.2
    rate = _peaked_rate(np.arange(200) * dt, t0=20)
    corr = CMod.g2m1_strexp(CMod.compute_displ_multilag(rate, LAGS_LONG, dt), 1.0) + rng.normal(0, 0.02, (len(LAGS_LONG), 200))
    res = CMod.fit_rate_regularized(corr, LAGS_LONG, dt, corr_model='strexp', rate_guess=np.full(200, 0.5))
    assert np.median(np.abs(res[5:-5] / rate[5:-5] - 1)) < 0.05
    _, info = CMod.fit_rate_regularized(corr, LAGS_LONG, dt, corr_model='strexp', corr_range=[0.2, 0.9], full_output=True)
    fitted = corr[info['mask']]
    assert np.all((fitted >= 0.2) & (fitted <= 0.9))
