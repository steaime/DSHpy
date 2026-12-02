"""Decay rates of correlations: models, inversion and fits, for stationary and non-stationary dynamics.

The correlation between two times t and t+tau decays with the "decay" accumulated between them:

    c(t, t+tau) = g(D(t, t+tau)),    D(t, t+tau) = integral of Gamma(t') dt' between t and t+tau

where Gamma(t) is the instantaneous decay rate and g is a model:
    - g2m1_parab, g2m1_affine: directional motion (flow with a parabolic or affine profile along the
      optical axis). Gamma = q*v, and D = q*(displacement): with q set, the functions of this module
      work with displacements and give velocities
    - g2m1_strexp: stretched (beta<1) or compressed (beta>1) exponential relaxation, g = exp(-D^beta),
      e.g. of soft glassy materials. With q=1, Gamma is the relaxation rate

This module works on one correlation function c(tau), or on one time-resolved correlation c(t, tau)
(a pixel, a region of interest, a DLS measurement). DSH.RateMaps uses it for every pixel of correlation maps.

    - Models and their inversion: g2m1_parab, g2m1_affine, g2m1_strexp, corr_model, g2m1_sample,
      invert_monotonic, invert_strexp, corr_inverter, invert_corr
    - Finite integrals of a rate (forward model): compute_displ_multilag, integral_operator, corr_from_rate
    - Constant rate: fit_rate_corr (fit of correlations), fit_rate_displ (linear fit of displacements),
      fit_strexp_corr (rate and stretching exponent)
    - Rate varying in time, quasi-stationary (one fit per time): rate_timetrace, signed_timetrace, tune_lag_mask
    - Rate varying in time, all times at once: fit_rate_integrals (linear, on displacements),
      fit_rate_regularized (from correlations, with regularization)
    - Monte-Carlo sampling (under development): mc_sample_rates, mc_start_positions, log_prior_corr, log_likelihood_corr,
      log_posterior_corr, corr_std_calc

Correlations c(t, t+tau) of a time-resolved measurement are arrays [lag, time]: element [i, j] correlates
times t[j] and t[j+lags[i]], with lags in samples (NaN where j+lags[i] is beyond the last time), as given
by compute_displ_multilag() and CorrMaps.GetCorrTimetrace().

These functions were in RateMaps (VelMaps up to version 1.1), which still exposes them.
"""
import functools
import logging

import numpy as np
import scipy.special as ssp
from scipy import optimize
from scipy import sparse
from scipy.sparse import linalg as splinalg
from scipy import stats
from scipy import ndimage as nd

from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def _q_displ(displ, q):
    if (q == 1.0):
        return displ
    else:
        return np.multiply(q, displ)

def _scale_g2m1(g, d0, baseline):
    """Rescales a correlation model g, equal to 1 at zero displacement and decaying to 0,
    so that it goes from d0 (zero displacement) to baseline (large displacements)"""
    return baseline + (d0 - baseline) * g

def g2m1_parab(displ, q, d0=1.0, baseline=0):
    """Simulates correlation data from given displacements
        under the assumption of parabolic velocity profile

    Parameters
    ----------
    q: scattering vector (float), in units of inverse displacements
    d0: correlation value limit at zero delay. Lower than 1.0 because of camera noise
    baseline: baseline for correlation function. Larger than 0.0 because of stray light

    Returns
    -------
    baseline + (d0 - baseline) * (pi/4) * |erf(sqrt(-i*q*displ))|^2 / |q*displ|
    (d0 at zero displacement). The model is even in displ, and decreases monotonically
    up to q*displ ~ 5.74 (first minimum, where g2-1 ~ 0.082*(d0-baseline) + baseline)
    """
    dotpr = _q_displ(displ, q)
    # NaN displacements (e.g. image pairs beyond the last image) give NaN, without warnings
    with np.errstate(invalid='ignore', divide='ignore'):
        g = (np.pi/4)*np.true_divide(np.square(np.abs(ssp.erf(np.sqrt(-1j*dotpr)))),np.abs(dotpr))
    # Limit for zero displacement (0/0 above)
    g = np.where(np.equal(dotpr, 0), 1.0, g)
    return _scale_g2m1(g, d0, baseline)[()]

def g2m1_affine(displ, q, d0=1.0, baseline=0):
    """Simulates correlation data from given displacements
        under the assumption of affine velocity profile

    Parameters
    ----------
    q: scattering vector (float), in units of inverse displacements
    d0: correlation value limit at zero delay. Lower than 1.0 because of camera noise
    baseline: baseline for correlation function. Larger than 0.0 because of stray light

    Returns
    -------
    baseline + (d0 - baseline) * [sin(q*displ)/(q*displ)]^2
    (d0 at zero displacement). The model is even in displ, and decreases monotonically
    up to q*displ = pi (first zero)
    """
    dotpr = _q_displ(displ, q)
    # np.sinc(x) = sin(pi*x)/(pi*x), and is 1 for x=0
    return _scale_g2m1(np.square(np.sinc(np.true_divide(dotpr, np.pi))), d0, baseline)

def g2m1_strexp(displ, q, d0=1.0, baseline=0, beta=1.0):
    """Simulates correlation data from given displacements,
        for a stretched (beta<1) or compressed (beta>1) exponential decay

    Parameters
    ----------
    q: scattering vector (float), in units of inverse displacements
    d0: correlation value limit at zero delay. Lower than 1.0 because of camera noise
    baseline: baseline for correlation function. Larger than 0.0 because of stray light
    beta: stretching exponent (float > 0).
          beta=1 gives a simple exponential, beta=2 a Gaussian decay

    Returns
    -------
    baseline + (d0 - baseline) * exp(-|q*displ|^beta)
    (same convention as CorrDecay.stretched_exp(), with rel_time = 1/rate).
    Here displ = rate * tau is the dimensionless "decay" accumulated over a delay tau,
    and rate is the relaxation rate (or, for beta=2, the width q*sigma_v of a Gaussian
    distribution of velocities, if q is set). The model is even in displ, and decreases
    monotonically with |displ|
    """
    dotpr = _q_displ(displ, q)
    return _scale_g2m1(np.exp(-np.power(np.abs(dotpr), beta)), d0, baseline)

def _strexp_max_dr(beta=1.0, min_g2m1=1e-4):
    # q*displ where exp(-(q*displ)^beta) decays to min_g2m1
    return np.power(-np.log(min_g2m1), 1.0/beta)

def corr_model(z_profile='Parabolic', beta=1.0):
    """Model for correlation data

    Parameters
    ----------
    z_profile : 'Parabolic'|'Affine'|'StrExp' (case insensitive)
    beta : stretching exponent (only used if z_profile=='StrExp')

    Returns
    -------
    model : function model(displ, q, d0=1.0, baseline=0) giving g2-1 for given displacements
    max_dr : q*displ until which the model decreases monotonically
             (truncated before the first minimum for 'Parabolic' and 'Affine',
             where g2-1 decays to 1e-4 for 'StrExp')
    """
    if (str(z_profile).upper()=='PARABOLIC'):
        return g2m1_parab, 4.5
    elif (str(z_profile).upper()=='AFFINE'):
        return g2m1_affine, 2.55
    elif (str(z_profile).upper()=='STREXP'):
        if not beta > 0:
            raise ValueError('Stretching exponent beta must be positive (' + str(beta) + ' given)')
        return functools.partial(g2m1_strexp, beta=beta), _strexp_max_dr(beta)
    else:
        raise ValueError(str(z_profile) + ' z profile not implemented yet. Available models: Parabolic, Affine, StrExp')

def g2m1_sample(zProfile='Parabolic', q=1.0, d0=1.0, baseline=0.0, sample_dr=None, max_dr=None, step_dr=0.001, beta=1.0):
    """Generate a lookup table for inverting correlation function
        to give the dot product q*dr, where q is the scattering vector
        and dt is the displacement cumulated over time delay tau and
        projected along q
        NOTE: by default displacements are sorted in descending order, and truncated so that
            correlations are increasing monotonically, to use invert_monotonic

    Parameters
    ----------
    zProfile : velocity profile for which correlation have to be modeled
                available options: Parabolic | Affine | StrExp
    q: scattering vector (float), in units of inverse displacements
    d0: correlation value limit at zero delay. Lower than 1.0 because of camera noise
    baseline: baseline for correlation function. Larger than 0.0 because of stray light
    sample_dr: if None, displacements will be linearly sampled and a 2D LUT will be returned
                otherwise, correlations will be computed using sample_dr as input displacements
                and a 1D result will be returned
    max_dr: sample until this maximum displacement (only used if sample_dr is None)
            if None, it will sample until the first correlation minimum
            (until g2-1 decays to 1e-4 for 'StrExp')
    step_dr: generate linearly spaced displacement points with this step (only used if sample_dr is None)
    beta: stretching exponent (only used if zProfile=='StrExp').
          NOTE: for 'StrExp', invert_strexp() inverts the model analytically, without lookup table
    """
    model, def_max_dr = corr_model(zProfile, beta)
    if max_dr is None:
        max_dr = def_max_dr
    if sample_dr is None:
        dr_g = np.zeros([2,int(max_dr/step_dr)])
        dr_g[0] = np.linspace(max_dr, step_dr, num=dr_g.shape[1])
        dr_g[1] = model(dr_g[0], q, d0, baseline)
    else:
        dr_g = model(sample_dr, q, d0, baseline)
    return dr_g


# --------------------------------------------------------------------------
# Inversion: from correlations to displacements
# --------------------------------------------------------------------------

def invert_monotonic(data, _lut, overflow_to_nan=False):
    """Invert monotonic function based on a lookup table
        NOTE: data in the lookup table are supposed to be sorted such that
        the second column (the y axis) is sorted in ascending order

    Parameters
    ----------
    data: array of correlation to be converted to displacements (any shape)
    _lut: lookup table for inversion (see g2m1_sample())
    overflow_to_nan : if true, set to NaN the elements smaller than the smallest
                displacement or larger than the largest displacement of the LUT
                NOTE: in practice, this sets to NaN correlations below step_dr (1e-3 by default)

    Returns
    -------
    array of displacements, same shape as data (NaN where data is NaN).
    Data above the LUT range give its smallest displacement, data below it give its largest one
    """
    data = np.asarray(data, dtype=float)
    # Same as bisect.bisect_left on the (ascending) correlations of the LUT
    index = np.searchsorted(_lut[1], data, side='left')
    res = np.asarray(_lut[0])[np.minimum(index, len(_lut[0])-1)]
    invalid = np.isnan(data)
    if overflow_to_nan:
        xmin, xmax = np.min(_lut[0]), np.max(_lut[0])
        with np.errstate(invalid='ignore'):
            invalid |= (data < xmin) | (data > xmax)
    return np.where(invalid, np.nan, res)[()]

def invert_strexp(data, d0=1.0, baseline=0.0, beta=1.0):
    """Analytic inversion of g2m1_strexp(): gives q*displ from correlation data

    Parameters
    ----------
    data: array of correlation data (g2-1)
    d0, baseline, beta: parameters of g2m1_strexp()

    Returns
    -------
    array of q*displ (>=0), same shape as data.
    Correlations above d0 give 0, correlations below baseline (and NaNs) give NaN
    """
    rel = np.true_divide(np.subtract(data, baseline), d0 - baseline)
    with np.errstate(invalid='ignore', divide='ignore'):
        res = np.power(-np.log(np.clip(rel, None, 1.0)), 1.0/beta)
        res = np.where(rel > 0, res, np.nan)
    return res[()]

@functools.lru_cache(maxsize=32)
def _cached_lut(z_profile, d0, baseline):
    lut = g2m1_sample(zProfile=z_profile, d0=d0, baseline=baseline)
    lut.flags.writeable = False
    return lut

def corr_inverter(z_profile='Parabolic', beta=1.0, d0=1.0, baseline=0.0):
    """Returns a function converting an array of correlation data into q*displacements

    'StrExp' is inverted analytically (invert_strexp), the other models with a lookup table
    (invert_monotonic, with overflow_to_nan=True), computed once and cached
    """
    if (str(z_profile).upper()=='STREXP'):
        corr_model(z_profile, beta) # validates beta
        return functools.partial(invert_strexp, d0=d0, baseline=baseline, beta=beta)
    else:
        corr_model(z_profile, beta) # validates z_profile
        return functools.partial(invert_monotonic, _lut=_cached_lut(str(z_profile).upper(), float(d0), float(baseline)), overflow_to_nan=True)

def invert_corr(corr, z_profile='Parabolic', q=1.0, beta=1.0, d0=1.0, baseline=0.0):
    """Converts correlations into displacements (or, for 'StrExp' with q=1, into accumulated decay Gamma*tau)

    Parameters
    ----------
    corr : array of correlation data (any shape)
    z_profile, beta : model (see corr_model())
    q : scattering vector. Displacements are in units of 1/q
    d0, baseline : correlation at zero delay and at long delays

    Returns
    -------
    array of displacements (>=0), same shape as corr. For 'Parabolic' and 'Affine', the model is
    inverted on its monotonic part only: correlations below its first minimum give the largest
    displacement of the lookup table (see invert_monotonic()). NaN where the inversion is not possible
    """
    return np.true_divide(corr_inverter(z_profile, beta, d0, baseline)(corr), q)


# --------------------------------------------------------------------------
# Finite integrals of a rate
# --------------------------------------------------------------------------

def compute_displ_multilag(v, lagtimes, dt=1.0):
    """Compute discrete displacements from a velocity array and a list of lagtimes
        (more generally: the integrals of a rate between t and t+tau)

    Parameters
    ----------
    v: array of instantaneous velocities (n timepoints, spaced by dt)
    lagtimes: (int) list of (positive) time delays, in units of dt (m delays)
    dt: time lag between points

    Returns
    -------
    dx: m x n matrix of finite displacements
    element [i,j] will be integral of v between j and j+lagtimes[i]:
    dt * (v[j+1] + ... + v[j+lagtimes[i]]), i.e. v[k] is the average velocity between k-1 and k.
    if j+lagtimes[i]>=len(v), it will be np.nan
    """
    lagtimes = np.asarray(lagtimes)
    res = np.ones((len(lagtimes), len(v)))*np.nan
    csums = np.cumsum(v)
    assert lagtimes.ndim==1
    for i in range(len(lagtimes)):
        res[i,:-lagtimes[i]] = dt*np.subtract(csums[lagtimes[i]:], csums[:-lagtimes[i]])
    return res

def integral_operator(n_times, lags, dt=1.0):
    """Sparse matrix A of the finite integrals computed by compute_displ_multilag()

    Parameters
    ----------
    n_times : number of time points
    lags : list of (positive, integer) time delays, in samples (m delays)
    dt : time between samples

    Returns
    -------
    A : scipy.sparse CSR matrix (m*n_times, n_times), such that A @ v, reshaped to (m, n_times),
        is compute_displ_multilag(v, lags, dt). Rows of pairs beyond the last time are zero
        (compute_displ_multilag() gives NaN there)
    """
    lags = np.asarray(lags, dtype=int)
    rows, cols = [], []
    for i, lag in enumerate(lags):
        if lag <= 0:
            raise ValueError('Time delays must be positive integers (' + str(lag) + ' given)')
        for k in range(1, lag+1):
            j = np.arange(0, n_times - lag)
            rows.append(i * n_times + j)
            cols.append(j + k)
    rows = np.concatenate(rows) if rows else np.zeros(0, dtype=int)
    cols = np.concatenate(cols) if cols else np.zeros(0, dtype=int)
    return sparse.csr_matrix((np.full(len(rows), float(dt)), (rows, cols)), shape=(len(lags) * n_times, n_times))

def corr_from_rate(rate, lags, dt=1.0, times=None, z_profile='Parabolic', q=1.0, beta=1.0, d0=1.0, baseline=0.0):
    """Correlations c(t, t+tau) [lag, time] predicted from a rate as a function of time (forward model)

    c(t_j, t_j+tau_i) = baseline + (d0-baseline) * g(q * D[i, j]), with D[i, j] the integral of the rate
    between t_j and t_{j+lags[i]}: rate[k] is the average rate between times k-1 and k (as in compute_displ_multilag())

    Parameters
    ----------
    rate : 1D array, rate at every time (NaNs propagate to the integrals that include them)
    lags : time delays, in samples (positive integers)
    dt : time between samples (used if times is None)
    times : None, or 1D array with the time of every sample, for non-uniform sampling
    z_profile, beta : model (see corr_model())
    q : scattering vector (the rate is in units of 1/q per unit time)
    d0, baseline : correlation at zero delay and at long delays

    Returns
    -------
    corr : 2D array [lag, time], NaN where t_j+tau_i is beyond the last time
    """
    rate = np.asarray(rate, dtype=float)
    if times is None:
        displ = compute_displ_multilag(rate, lags, dt)
    else:
        times = np.asarray(times, dtype=float)
        if times.shape != rate.shape:
            raise ValueError('times must have one element per time ({0} given, {1} needed)'.format(times.shape, rate.shape))
        # rate[k] * (t[k] - t[k-1]): rate[0] does not enter
        displ = compute_displ_multilag(np.concatenate([[0.0], rate[1:] * np.diff(times)]), lags, 1.0)
    return _scale_g2m1(corr_model(z_profile, beta)[0](displ, q), d0, baseline)


# --------------------------------------------------------------------------
# Constant rate
# --------------------------------------------------------------------------

def _in_yrange(values, yrange):
    """Boolean array, True where yrange[0] <= values <= yrange[1]
    yrange: None (no restriction) or [min, max]. min or max can be None (no bound)
    NaN values are never in range
    """
    values = np.asarray(values, dtype=float)
    res = np.isfinite(values)
    if yrange is not None:
        if yrange[0] is not None:
            res &= values >= yrange[0]
        if yrange[1] is not None:
            res &= values <= yrange[1]
    return res

def _finite_mean(values, default=0.0):
    """Mean of the finite elements of values (default if there are none)"""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) > 0:
        return np.mean(values)
    else:
        return default

def _validate_yrange(yrange):
    if yrange is None:
        return None
    try:
        if len(yrange) != 2:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError('fit_yrange must be None or a couple of values [min, max] (' + str(yrange) + ' given)')
    return [None if (v is None or not np.isfinite(v)) else float(v) for v in yrange]

FIT_METHODS = ['linfit', 'lstsq', 'lstsq_wint', 'mean']

def _validate_method(method):
    method = str(method).lower()
    if method not in FIT_METHODS:
        raise ValueError('Unknown method ' + str(method) + '. Available methods: ' + ', '.join(FIT_METHODS))
    return method

def _validate_process_options(method, fit_corr, fit_yrange):
    """Checks options of rate_timetrace() (and RateMaps.ProcessMultiPixel()): returns method (lowercase) and fit_yrange (validated)"""
    method = _validate_method(method)
    if (fit_corr and method == 'mean'):
        raise ValueError('method="mean" (average of point-wise slopes of displacements) cannot be used with fit_corr=True')
    return method, _validate_yrange(fit_yrange)

def _all_equal(dt, rtol=1e-9):
    """True if all time delays are equal (within rtol, for non-uniform sampling), or if there are none"""
    dt = np.asarray(dt, dtype=float)
    if len(dt) == 0:
        return True
    return np.max(dt) - np.min(dt) <= rtol * np.max(np.abs(dt))

def fit_rate_displ(dt, dr, method='linfit', offset=0.0):
    """Rate from displacements measured at different time delays: linear fit dr = rate * dt + offset

    Parameters
    ----------
    dt : 1D array of time delays (signed, if displacements are signed)
    dr : 1D array of displacements (e.g. from invert_corr()), same length as dt. NaNs are ignored
    method : 'linfit'|'lstsq'|'lstsq_wint'|'mean'
             'linfit' : linear regression with intercept (scipy.stats.linregress)
             'lstsq' : least squares with zero intercept (numpy.linalg.lstsq)
             'lstsq_wint' : least squares with intercept (same rate as 'linfit')
             'mean' : average of the point-wise slopes dr/dt (zero delays excluded)
    offset : intercept used by 'linfit' when all delays are equal, within a relative tolerance of 1e-9
             (the intercept cannot be fitted then)

    Returns
    -------
    rate : slope (NaN if there are no data at nonzero delay)
    offset : intercept (0 for 'lstsq' and 'mean')
    err : 'linfit': standard error on the slope (NaN if all delays are equal);
          'lstsq', 'lstsq_wint': sum of squared residuals (NaN if the fit is exact);
          'mean': standard deviation of the point-wise slopes
    """
    method = _validate_method(method)
    dt = np.asarray(dt, dtype=float)
    dr = np.asarray(dr, dtype=float)
    valid = np.isfinite(dt) & np.isfinite(dr)
    dt, dr = dt[valid], dr[valid]
    if (np.count_nonzero(dt) == 0):
        # No data at nonzero lag: rate cannot be determined
        return np.nan, np.nan, np.nan
    if method=='linfit':
        if _all_equal(dt):
            slope = (np.nanmean(dr)-offset)*1.0/dt[0]
            return slope, offset, np.nan
        slope, intercept, _, _, std_err = stats.linregress(dt, dr)
        return slope, intercept, std_err
    elif method=='lstsq':
        # lstsq returns the slope as a 1-element array
        coeffs, residuals, _, _ = np.linalg.lstsq(dt[:,np.newaxis], dr, rcond=None)
        return coeffs[0], 0, (residuals[0] if len(residuals) > 0 else np.nan)
    elif method=='lstsq_wint':
        matrix, residuals, _, _ = np.linalg.lstsq(np.vstack([dt, np.ones(len(dt))]).T, dr, rcond=None)
        return matrix[0], matrix[1], (residuals[0] if len(residuals) > 0 else np.nan)
    else:
        # Point-wise slopes are not defined at zero delay
        nonzero_dt = dt != 0
        cur_slopes = np.true_divide(dr[nonzero_dt], dt[nonzero_dt])
        return np.nanmean(cur_slopes), 0, np.nanstd(cur_slopes)

def fit_rate_corr(dt, corr, model, q=1.0, offset=0.0, max_dr=4.5, n_grid=40):
    """Nonlinear least-squares fit of correlation data at different time delays
        with the model g2-1 = model(rate * dt + offset, q)

    This is the same model of the linear fit of displacements dr = rate * dt + offset
    (fit_rate_displ(), on correlations inverted into displacements),
    but the residuals are minimized on correlations, without inversion

    Parameters
    ----------
    dt : 1D array of time delays (signed, if lagtimes are signed)
    corr : 1D array of correlation data (g2-1), same length as dt
    model : function model(displ, q) giving correlations from displacements (e.g. g2m1_parab)
    q : scattering vector (float), in units of inverse displacements
    offset : float or None. Displacement at zero delay (intercept of the linear model)
             if None, it will be fitted together with the rate.
             Otherwise, it will be kept fixed to the given value
    max_dr : q*displacement until which the model decreases monotonically.
             The initial guess for the rate is searched among rates giving q*displacements
             up to max_dr at the shortest (nonzero) delay
    n_grid : number of rates (log-spaced) tested to find the initial guess

    Returns
    -------
    rate : best fit rate (NaN if data are not enough to fit)
    offset : best fit (or fixed) offset
    rss : sum of squared residuals
    rate_err : standard error on the rate, estimated from the Jacobian of the fit
               (NaN if there are no more data than fit parameters)
    """
    dt = np.asarray(dt, dtype=float)
    corr = np.asarray(corr, dtype=float)
    valid = np.isfinite(dt) & np.isfinite(corr)
    dt, corr = dt[valid], corr[valid]
    fit_offset = offset is None
    num_params = 2 if fit_offset else 1
    nonzero_dt = np.abs(dt[dt!=0])
    if (len(nonzero_dt) == 0 or len(np.unique(dt)) < num_params):
        return np.nan, (np.nan if fit_offset else offset), np.nan, np.nan

    # Initial guess: best rate on a log-spaced grid (with zero offset if it has to be fitted)
    b0 = 0.0 if fit_offset else offset
    grid = (max_dr / (q * np.min(nonzero_dt))) * np.logspace(-4, 0, n_grid)
    grid_sse = np.nansum(np.square(model(np.add(np.outer(grid, dt), b0), q) - corr), axis=1)
    p0 = [grid[np.argmin(grid_sse)]]
    if fit_offset:
        p0.append(0.0)

    def _residuals(p):
        return model(p[0] * dt + (p[1] if fit_offset else b0), q) - corr

    # Levenberg-Marquardt (MINPACK). NOTE: optimize.least_squares(method='lm') gives the same
    # result, but its overhead makes it ~3 times slower on these small problems
    popt, cov_x, infodict, _, ier = optimize.leastsq(_residuals, p0, full_output=True)
    if ier not in [1, 2, 3, 4]:
        return np.nan, (np.nan if fit_offset else offset), np.nan, np.nan
    rate = popt[0]
    fit_b = popt[1] if fit_offset else offset
    rss = np.sum(np.square(infodict['fvec']))
    # model(rate*dt+offset) == model(-rate*dt-offset): report the solution with a positive rate
    if (rate < 0 and (fit_offset or offset == 0)):
        rate, fit_b = -rate, -fit_b

    if (len(corr) > num_params and cov_x is not None):
        rate_err = np.sqrt(cov_x[0,0] * rss / (len(corr) - num_params))
    else:
        rate_err = np.nan
    return rate, fit_b, rss, rate_err

def fit_strexp_corr(dt, corr, q=1.0, beta_bounds=(0.2, 4.0), d0=1.0, baseline=0.0, rate_guess=None, beta_guess=None):
    """Fits correlation data with a stretched or compressed exponential, finding both the rate and the exponent:
        g2-1 = g2m1_strexp(rate*dt, q, d0, baseline, beta) = baseline + (d0-baseline) * exp(-|q*rate*dt|^beta)

    Nonlinear least squares (scipy.optimize.least_squares), with beta restricted to beta_bounds.
    To fit the rate with a known exponent, use fit_rate_corr() with model=functools.partial(g2m1_strexp, beta=beta),
    or RateMaps(..., z_profile='StrExp', beta=beta) with fit_corr=True

    Parameters
    ----------
    dt : 1D array of time delays (their sign is ignored)
    corr : 1D array of correlation data (g2-1), same length as dt. NaNs are ignored
    q : scattering vector (float). With q=1 (default), rate is the relaxation rate 1/tau_c
    beta_bounds : [min, max] bounds for the exponent beta. Default: [0.2, 4]
    d0, baseline : correlation at zero delay and at long delays (kept fixed)
    rate_guess, beta_guess : initial guesses for the fit. If None, they are estimated from a linear fit
                of log(-log(g)) as a function of log(dt), with g = (corr-baseline)/(d0-baseline):
                for a stretched exponential, the slope is beta and the intercept beta*log(q*rate)

    Returns
    -------
    rate : best fit rate (NaN if data are not enough: at least 2 different nonzero delays are needed)
    beta : best fit exponent (it can be on one of the bounds)
    rss : sum of squared residuals
    rate_err, beta_err : standard errors, estimated from the Jacobian of the fit
                (NaN if there are no more data than the 2 fit parameters)
    """
    beta_bounds = [float(b) for b in beta_bounds]
    if not (len(beta_bounds) == 2 and 0 < beta_bounds[0] < beta_bounds[1]):
        raise ValueError('beta_bounds must be [min, max], with 0 < min < max (' + str(beta_bounds) + ' given)')
    dt = np.abs(np.asarray(dt, dtype=float))
    corr = np.asarray(corr, dtype=float)
    valid = np.isfinite(dt) & np.isfinite(corr)
    dt, corr = dt[valid], corr[valid]
    nan_res = (np.nan, np.nan, np.nan, np.nan, np.nan)
    if len(np.unique(dt[dt > 0])) < 2:
        return nan_res

    # Initial guess: linear fit of log(-log g) vs log(dt), on data that can be linearized
    if (rate_guess is None or beta_guess is None):
        g = (corr - baseline) / (d0 - baseline)
        lin = (dt > 0) & (g > 0) & (g < 1)
        slope, intercept = np.nan, np.nan
        if len(np.unique(dt[lin])) >= 2:
            slope, intercept = np.polyfit(np.log(dt[lin]), np.log(-np.log(g[lin])), 1)
        if beta_guess is None:
            beta_guess = slope if (np.isfinite(slope) and slope > 0) else 1.0
        if rate_guess is None:
            if (np.isfinite(slope) and slope > 0):
                rate_guess = np.exp(intercept / slope) / q
            elif np.any(lin):
                rate_guess = np.median(np.power(-np.log(g[lin]), 1.0 / np.clip(beta_guess, *beta_bounds)) / (q * dt[lin]))
            else:
                rate_guess = 1.0 / (q * np.median(dt[dt > 0]))
    beta_guess = float(np.clip(beta_guess, *beta_bounds))
    rate_guess = float(rate_guess) if (np.isfinite(rate_guess) and rate_guess > 0) else 1.0 / (q * np.median(dt[dt > 0]))

    def _residuals(p):
        return g2m1_strexp(p[0] * dt, q, d0, baseline, beta=p[1]) - corr

    fit_res = optimize.least_squares(_residuals, [rate_guess, beta_guess], bounds=([0, beta_bounds[0]], [np.inf, beta_bounds[1]]),
                                     x_scale='jac', method='trf')
    if not fit_res.success:
        return nan_res
    rate, beta = fit_res.x
    rss = np.sum(np.square(fit_res.fun))
    rate_err, beta_err = np.nan, np.nan
    if len(corr) > 2:
        cov = np.linalg.pinv(np.dot(fit_res.jac.T, fit_res.jac)) * rss / (len(corr) - 2)
        rate_err, beta_err = np.sqrt(np.diag(cov))
    return rate, beta, rss, rate_err, beta_err


# --------------------------------------------------------------------------
# Rate varying in time: quasi-stationary analysis (one fit per time)
# --------------------------------------------------------------------------

def tune_lag_mask(try_mask, lagzero_idx, mask_opening=None, consec_only=True, max_holes=0, symm_only=False, signed_lags=False,
                  corrdata=None, generous_cutoff=0.0):
    """Selects the time delays used to fit the rate at one time (see rate_timetrace())

    Parameters
    ----------
    try_mask : 1D boolean array, one element per time delay (arranged as by signed_timetrace()).
               First guess for the mask (e.g. correlations above a cutoff)
    lagzero_idx : index of zero lag (separating negative from positive time delays)
    mask_opening, consec_only, max_holes, symm_only, signed_lags : see rate_timetrace()
    corrdata : 1D float array, optional. Array of correlation data
               it is used if final mask is too short, to slightly relax the correlation threshold
    generous_cutoff : relaxed threshold used with corrdata

    Returns
    -------
    use_mask : 1D boolean array. Mask to be used for linear fit
    """
    temp_mask = np.asarray(try_mask, dtype=bool)
    if (mask_opening is not None and np.count_nonzero(try_mask) > 2):
        for cur_open_range in range(mask_opening, 2, -1):
            # remove thresholding noise by removing N-lag-wide unmasked domains
            cur_mask_denoise = nd.binary_opening(try_mask, structure=np.ones(cur_open_range))
            if (np.count_nonzero(try_mask) > 2):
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
            if ilag_relpos>lagzero_idx:
                use_mask[lagzero_idx+ilag_relpos] = False
            else:
                cur_both = (use_mask[lagzero_idx+ilag_relpos] and use_mask[lagzero_idx-ilag_relpos])
                use_mask[lagzero_idx+ilag_relpos] = cur_both
                use_mask[lagzero_idx-ilag_relpos] = cur_both

    # Only use zero lag correlation when dealing with signed lagtimes
    use_mask[lagzero_idx] = signed_lags

    if (np.count_nonzero(use_mask) <= 1):
        use_mask[lagzero_idx] = True
        # Eventually use correlation data, if available
        if corrdata is not None:
            # If there are not enough useful correlation values,
            # check if the first available lagtimes can be used at least with a generous cutoff
            # If they are, use them, otherwise just set that cell to nan
            if (lagzero_idx+1 < len(try_mask)):
                if (corrdata[lagzero_idx+1] > generous_cutoff):
                    use_mask[lagzero_idx+1] = True
            if (lagzero_idx > 0):
                if (corrdata[lagzero_idx-1] > generous_cutoff):
                    use_mask[lagzero_idx-1] = True

    return use_mask

def signed_timetrace(corr, lags, dt=1.0, times=None):
    """Arranges correlations c(t, t+tau) [lag, time] with both signs of the time delay,
    as CorrMaps.GetCorrTimetrace(lagFlip='BOTH'): for every time t, the correlations with
    earlier times, c(t-tau, t) ("flipped" delays), and with later times, c(t, t+tau)

    Parameters
    ----------
    corr : 2D array [lag, time]: element [i, j] correlates times j and j+lags[i]
    lags : time delays, in samples (positive integers. Zero delays are discarded)
    dt : time between samples (used if times is None)
    times : None, or 1D array with the time of every sample, for non-uniform sampling

    Returns
    -------
    corr_signed : 2D array [2m+1, time]: rows are delays -lags[m-1], ..., -lags[0], 0, lags[0], ..., lags[m-1]
                  (lags sorted in ascending order), 1 at zero delay, NaN where the pair is not available
    lag_list : list of the 2m+1 delays (absolute values, in samples)
    lag_flip : list of 2m+1 booleans, True for negative delays
    delays : 2D array [2m+1, time] with the time delays (absolute values, in units of dt or times)
    """
    corr = np.asarray(corr, dtype=float)
    lags = np.asarray(lags, dtype=int)
    if (corr.ndim != 2 or corr.shape[0] != len(lags)):
        raise ValueError('corr must be a 2D array [lag, time] with one row per lag ({0} lags, shape {1} given)'.format(len(lags), corr.shape))
    keep = lags > 0
    corr, lags = corr[keep], lags[keep]
    order = np.argsort(lags, kind='stable')
    corr, lags = corr[order], lags[order]
    n_lag, n_t = corr.shape
    uniform = times is None
    if not uniform:
        times = np.asarray(times, dtype=float)
        if times.shape != (n_t,):
            raise ValueError('times must have one element per time ({0} given, {1} needed)'.format(times.shape, n_t))
    corr_signed = np.full((2*n_lag+1, n_t), np.nan)
    delays = np.full_like(corr_signed, np.nan)
    corr_signed[n_lag] = 1.0
    delays[n_lag] = 0.0
    for i, lag in enumerate(lags):
        if lag >= n_t:
            continue
        cur_delays = np.full(n_t-lag, lag * float(dt)) if uniform else (times[lag:] - times[:-lag])
        # c(t, t+tau)
        corr_signed[n_lag+1+i, :n_t-lag] = corr[i, :n_t-lag]
        delays[n_lag+1+i, :n_t-lag] = cur_delays
        # c(t-tau, t)
        corr_signed[n_lag-1-i, lag:] = corr[i, :n_t-lag]
        delays[n_lag-1-i, lag:] = cur_delays
    lag_list = [int(l) for l in lags[::-1]] + [0] + [int(l) for l in lags]
    lag_flip = [True]*n_lag + [False]*(n_lag+1)
    return corr_signed, lag_list, lag_flip, delays

def rate_timetrace(corr, lags, dt=1.0, lag_flip=None, times=None, z_profile='Parabolic', q=1.0, beta=1.0,
                   signed_lags=False, symm_only=False, consec_only=True, max_holes=0, mask_opening=None,
                   conservative_cutoff=0.3, generous_cutoff=0.15, method='lstsq', fit_corr=False, fit_yrange=None,
                   full_output=False):
    """Rate as a function of time from time-resolved correlations, under the quasi-stationary assumption

    At every time t, the rate is assumed constant over the time delays used: correlations are fitted with
    the model of a constant rate, g(rate*tau + offset). This holds if the rate changes slowly compared to
    the correlation time. By default (fit_corr=False), correlations are converted into displacements dr
    (inverting the model, see invert_corr()), and the rate is the slope of a linear fit of dr as a function
    of the time delay (fit_rate_displ()). With fit_corr=True, correlations are fitted directly (fit_rate_corr()).
    Correlations with both earlier and later times are used, so that the rate is centered on t (see symm_only).
    The selection of the time delays fitted at every time is done by tune_lag_mask().

    This is the analysis of every pixel by RateMaps.ProcessMultiPixel()

    Parameters
    ----------
    corr : 2D array of correlations.
           If lag_flip is None: c(t, t+tau) as [lag, time] (element [i, j] correlates times j and j+lags[i]),
           e.g. a cI file of ROIproc (transposed) or the output of compute_displ_multilag() through a model.
           Otherwise, correlations arranged with both signs of the time delays, as given by
           CorrMaps.GetCorrTimetrace(lagFlip='BOTH') or signed_timetrace(), with zero delay in the central row
    lags : time delays, in samples (positive integers if lag_flip is None; lagList of GetCorrTimetrace otherwise)
    dt : time between samples (physical units: rates are in units of 1/dt)
    lag_flip : None, or list of booleans (True for negative delays), as given by GetCorrTimetrace(lagFlip='BOTH')
    times : None, or 1D array with the time of every sample, for non-uniform sampling (only if lag_flip is None)
    z_profile : model relating correlations to displacements: 'Parabolic'|'Affine'|'StrExp' (see corr_model())
    q : scattering vector. Rates are in units of 1/q per unit time (velocities for 'Parabolic' and 'Affine').
        With q=1 and 'StrExp', the rate is the relaxation rate
    beta : stretching exponent of 'StrExp'
    signed_lags : if True, lagtimes will have a positive or negative sign according to whether
                the current time is the first one or the second one correlated
                In this case, displacements will also be assigned the same sign as the lag
                otherwise, we will work with absolute values only
                Working with absolute values will "flatten" the linear fits, reducing slopes and increasing intercepts
                It does a much better job accounting for noise contributions to corr(tau->0)
                if signed_lags==False, the artificial correlation value at lag==0 will not be processed
                (it is highly recommended to set signed_lags to False)
    symm_only : only considers time delays for which both positive and negative data are available.
                If symm_only==True, the rate at t is evaluated using data actually centered on t
    consec_only : if True only select correlation chunk with consecutive True value of the mask around tau=0
                Note: it is highly recommended to use consec_only==True
    max_holes : integer, only used if consec_only==True.
                Largest hole to be ignored before chunk is considered as discontinued
    mask_opening : None or integer > 1.
                if not None, apply binary_opening to the mask as a function of lagtime
                This removes thresholding noise by removing N-lag-wide unmasked domains where N=mask_opening
    conservative_cutoff : only consider correlation data above this threshold value
    generous_cutoff : when correlations above conservative_cutoff are not enough for linear fitting,
                include first lagtimes provided correlation data is above this more generous threshold
                Note: for parabolic profiles, the first correlation minimum is 0.083,
                the first maximum after that is 0.132. Don't go below that!
    method : 'linfit'|'lstsq'|'lstsq_wint'|'mean' (see fit_rate_displ())
                With fit_corr=True, 'linfit' and 'lstsq_wint' fit the offset (and give the same rates,
                but different errors), 'lstsq' sets it to 0, and 'mean' cannot be used
    fit_corr : if False, fit displacements obtained by inverting correlations (see above).
                if True, skip the inversion and fit correlations with a nonlinear least-squares fit
    fit_yrange : None or [min, max]. If set, only fit data in this range. min or max can be None (no bound)
                if fit_corr==False, range of displacements (absolute values, in units of 1/q)
                if fit_corr==True, range of correlation values
                The range restricts the data selected with conservative_cutoff and generous_cutoff
    full_output : if True, also return offsets, errors and masks

    Returns
    -------
    rate : 1D array, rate as a function of time
    if full_output:
        offset : 1D array, intercepts of the fits (displacement at zero delay)
        err : 1D array, errors: standard error on the slope ('linfit'), sum of squared residuals
              ('lstsq', 'lstsq_wint': on correlations if fit_corr==True), standard deviation of
              point-wise slopes ('mean')
        mask : 2D boolean array [delay, time], data used in the fits (delays arranged as by signed_timetrace())
    """
    method, fit_yrange = _validate_process_options(method, fit_corr, fit_yrange)
    if lag_flip is None:
        corr, lags, lag_flip, delays = signed_timetrace(corr, lags, dt=dt, times=times)
        corr[~np.isfinite(delays)] = np.nan
    else:
        if times is not None:
            raise ValueError('times can only be used with correlations c(t, t+tau) [lag, time] (lag_flip=None)')
        corr = np.array(corr, dtype=float)
        lags = np.asarray(lags)
        lag_flip = np.broadcast_to(np.asarray(lag_flip, dtype=bool), lags.shape)
        if not np.any(lags == 0):
            # No zero delay (e.g. correlation maps without d0, not saved or not coarse-grained):
            # add it after the flipped delays, which come first
            zero_lidx = int(np.count_nonzero(lag_flip))
            corr = np.insert(corr, zero_lidx, 1.0, axis=0)
            lags = np.insert(lags, zero_lidx, 0)
            lag_flip = np.insert(lag_flip, zero_lidx, False)
        delays = np.multiply(np.asarray(lags)[:, np.newaxis], dt) * np.ones((1, corr.shape[1]))
    lags = np.asarray(lags)
    lag_flip = np.asarray(lag_flip, dtype=bool)

    # Set the row of zero delay (d0, central row with both signs of the delays) to ones and set zero correlations to NaN
    zero_lidx = int(np.flatnonzero(lags == 0)[0])
    corr[zero_lidx,:] = 1.0
    corr[np.where(corr==0)] = np.nan
    if signed_lags:
        lagsign = np.ones_like(lags, dtype=np.int8)
        lagsign[lag_flip] = -1

    if fit_corr:
        model, model_max_dr = corr_model(z_profile, beta)
        fit_offset = method in ['linfit', 'lstsq_wint']
    else:
        corr_to_qdr = corr_inverter(z_profile, beta)

    n_t = corr.shape[1]
    rate = np.zeros(n_t)
    # Intercepts are also needed to fit points with a single lagtime (method=='linfit')
    interc = np.zeros(n_t)
    fiterr = np.zeros(n_t)
    use_mask = np.empty_like(corr, dtype=bool)

    for tidx in range(n_t):

        # Fine tune selection of lags to include
        cur_corr = corr[:,tidx]
        cur_try_mask = cur_corr > conservative_cutoff
        use_mask[:,tidx] = tune_lag_mask(cur_try_mask, zero_lidx, mask_opening, consec_only, max_holes,
                                         symm_only, signed_lags, corrdata=cur_corr, generous_cutoff=generous_cutoff)
        # NOTE: cur_mask is a view: changes are saved in use_mask too
        cur_mask = use_mask[:,tidx]

        # Data to be fitted: correlations or displacements (unsigned)
        if fit_corr:
            cur_y = cur_corr
        else:
            cur_y = np.full(cur_corr.shape, np.nan)
            cur_y[cur_mask] = np.true_divide(corr_to_qdr(cur_corr[cur_mask]), q)
        # Discard data that could not be inverted, or out of fit_yrange
        cur_mask &= _in_yrange(cur_y, fit_yrange)

        cur_dt = delays[cur_mask, tidx]
        cur_y = cur_y[cur_mask]
        if signed_lags:
            cur_dt = np.multiply(cur_dt, lagsign[cur_mask])

        if fit_corr:
            # Nonlinear fit of correlations
            if not fit_offset:
                fix_offset = 0.0
            elif _all_equal(cur_dt):
                # Not enough lags to fit the offset: as for method=='linfit',
                # use the average of the offsets fitted at previous times
                fix_offset = _finite_mean(interc[:tidx], default=0.0)
            else:
                fix_offset = None
            slope, intercept, rss, slope_err = fit_rate_corr(cur_dt, cur_y, model, q=q, offset=fix_offset, max_dr=model_max_dr)
            std_err = slope_err if method=='linfit' else rss
        else:
            # Linear fit of displacements
            cur_dr = cur_y
            if signed_lags:
                cur_dr = np.multiply(cur_dr, lagsign[cur_mask])
            fallback_offset = 0.0
            if (method=='linfit' and np.count_nonzero(cur_dt) > 0 and _all_equal(cur_dt)):
                # Not enough lags to fit the intercept: use the average of the intercepts fitted at previous times
                fallback_offset = _finite_mean(interc[:tidx], default=0.0)
            slope, intercept, std_err = fit_rate_displ(cur_dt, cur_dr, method=method, offset=fallback_offset)

        rate[tidx] = slope
        interc[tidx] = intercept
        fiterr[tidx] = std_err

    if full_output:
        return rate, interc, fiterr, use_mask
    else:
        return rate


# --------------------------------------------------------------------------
# Rate varying in time: all times at once, with regularization
# --------------------------------------------------------------------------

def _diff_operator(n, order):
    """Sparse finite-difference operator of given order (0: identity), shape (n-order, n)"""
    if order not in [0, 1, 2]:
        raise ValueError('reg_order must be 0, 1 or 2 (' + str(order) + ' given)')
    res = sparse.identity(n, format='csr')
    for _ in range(order):
        res = (sparse.eye(res.shape[0]-1, res.shape[0], k=1) - sparse.eye(res.shape[0]-1, res.shape[0])) @ res
    return sparse.csr_matrix(res)

def _rate_scale(displ, delays):
    """Typical rate from finite integrals: median of displ/delay (positive values only)"""
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.true_divide(displ, delays)
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    return np.median(ratio) if len(ratio) > 0 else 1.0

def fit_rate_integrals(displ, lags, dt=1.0, reg_param=1e-2, reg_order=2, weights=None, nonneg=True, rate_scale=None, full_output=False):
    """Rate as a function of time from its finite integrals: regularized linear least squares

    The integrals D[i, j] of the rate between times j and j+lags[i] (e.g. displacements obtained by
    inverting correlations, see invert_corr()) are linear in the rate: D = A @ rate, with A given by
    integral_operator(). All times are fitted at once, minimizing

        mean(weights^2 * (A @ rate - D)^2) + reg_param * mean((L @ rate)^2) / rate_scale^2

    where L is the finite-difference operator of order reg_order (2: curvature, 1: slope, 0: value).
    This does not assume that the rate is constant over the time delays: it works also when
    the rate changes faster than the correlation time, where rate_timetrace() fails.

    Parameters
    ----------
    displ : 2D array [lag, time] of finite integrals (displacements). NaNs are ignored
    lags : time delays, in samples (positive integers), one per row of displ
    dt : time between samples
    reg_param : regularization parameter (>= 0). Larger values give smoother rates
    reg_order : order of the finite differences penalized (0, 1 or 2)
    weights : None, or 2D array like displ, weights of the data (e.g. 1/uncertainty)
    nonneg : if True, constrain the rate to be >= 0 (scipy.optimize.lsq_linear)
    rate_scale : typical rate, normalizing the regularization term. If None, the median of displ/delay
    full_output : if True, also return a dict with the fitted integrals ('displ_fit', [lag, time]),
                  'chi2' (first term of the cost function) and 'roughness' (second term, divided by reg_param)

    Returns
    -------
    rate : 1D array, rate as a function of time (in units of displ per unit dt).
           rate[k] is the average rate between times k-1 and k (as in compute_displ_multilag()).
           rate[0] does not enter any integral: it is only set by the regularization
    """
    displ = np.asarray(displ, dtype=float)
    lags = np.asarray(lags, dtype=int)
    n_lag, n_t = displ.shape
    if n_lag != len(lags):
        raise ValueError('displ must have one row per lag ({0} lags, shape {1} given)'.format(len(lags), displ.shape))
    if reg_param < 0:
        raise ValueError('reg_param must be >= 0 (' + str(reg_param) + ' given)')
    A = integral_operator(n_t, lags, dt)
    w = np.ones_like(displ) if weights is None else np.broadcast_to(np.asarray(weights, dtype=float), displ.shape)
    valid = (np.isfinite(displ) & np.isfinite(w) & (np.asarray(A.getnnz(axis=1)).reshape(displ.shape) > 0)).ravel()
    n_valid = np.count_nonzero(valid)
    if n_valid == 0:
        raise ValueError('No valid data to fit')
    if rate_scale is None:
        rate_scale = _rate_scale(displ, lags[:, np.newaxis] * dt)
    w_valid = w.ravel()[valid] / np.sqrt(n_valid)
    A_data = sparse.diags(w_valid) @ A[valid]
    b_data = w_valid * displ.ravel()[valid]
    L = _diff_operator(n_t, reg_order)
    reg_weight = np.sqrt(reg_param / max(L.shape[0], 1)) / rate_scale
    A_all = sparse.vstack([A_data, reg_weight * L], format='csr')
    b_all = np.concatenate([b_data, np.zeros(L.shape[0])])
    if nonneg:
        res = optimize.lsq_linear(A_all, b_all, bounds=(0, np.inf), method='trf', lsmr_tol='auto', max_iter=None, tol=1e-10)
        rate = res.x
    else:
        rate = splinalg.lsqr(A_all, b_all, atol=1e-12, btol=1e-12, iter_lim=20*n_t)[0]
    if full_output:
        displ_fit = (A @ rate).reshape(displ.shape)
        displ_fit[~valid.reshape(displ.shape)] = np.nan
        info = {'displ_fit': displ_fit,
                'chi2': float(np.sum(np.square(A_data @ rate - b_data))),
                'roughness': float(np.mean(np.square(L @ rate))) / rate_scale**2 if L.shape[0] > 0 else 0.0}
        return rate, info
    return rate

def _model_derivative(model, x, h=1e-6):
    """Derivative of model(x, 1.0) with respect to x (central differences)"""
    return (model(x + h, 1.0) - model(x - h, 1.0)) / (2 * h)

def fit_rate_regularized(corr, lags, dt=1.0, z_profile='Parabolic', q=1.0, beta=1.0, d0=1.0, baseline=0.0, corr_range=None,
                         reg_param=1e-2, reg_order=2, fit_corr=True, nonneg=True, rate_guess=None, full_output=False):
    """Rate as a function of time from time-resolved correlations c(t, t+tau), fitting all times at once

    The model is c(t_j, t_j+tau_i) = g(q * D[i, j]), with D = A @ rate the finite integrals of the rate
    (integral_operator(), compute_displ_multilag()). Unlike rate_timetrace(), this does not assume that the
    rate is constant over the time delays (quasi-stationary assumption), but it needs a regularization:
    a penalty on the roughness of the rate (finite differences of order reg_order), weighted by reg_param.

    fit_corr=False: correlations are inverted into displacements, which are fitted by linear least squares
                    (fit_rate_integrals()), weighted by |dg/dD| so that residuals are approximately those of
                    the correlations. Fast; correlations that cannot be inverted are discarded. Correlations
                    close to the baseline give noisy and biased displacements: exclude them with corr_range
                    (e.g. corr_range=[0.1, None])
    fit_corr=True: correlations are fitted directly (nonlinear least squares, scipy.optimize.least_squares),
                   starting from the result of fit_corr=False (or from rate_guess). Slower, but it uses all data
                   and does not amplify the noise of correlations close to d0

    The cost function is mean((g(q*A@rate) - c)^2) + reg_param * mean((L@rate)^2) / rate_scale^2,
    with rate_scale a typical rate (median of the inverted displacements divided by the delays).

    Parameters
    ----------
    corr : 2D array [lag, time]: element [i, j] correlates times j and j+lags[i]. NaNs are ignored
    lags : time delays, in samples (positive integers), one per row of corr
    dt : time between samples
    z_profile, beta : model (see corr_model())
    q : scattering vector. The rate is in units of 1/q per unit time (velocity for flows;
        relaxation rate for 'StrExp' with q=1)
    d0, baseline : correlation at zero delay and at long delays
    corr_range : None or [min, max]: only fit correlations in this range (either bound can be None)
    reg_param : regularization parameter (>= 0). Larger values give smoother rates
    reg_order : order of the finite differences penalized (0, 1 or 2)
    fit_corr : see above
    nonneg : if True, constrain the rate to be >= 0
    rate_guess : initial guess for fit_corr=True (1D array, one value per time). If None, the result
                 of fit_corr=False
    full_output : if True, also return a dict with 'corr_fit' (model correlations, [lag, time], NaN where
                  data are not fitted), 'chi2' (mean squared residual on correlations), 'roughness',
                  'mask' (data fitted) and 'success'

    Returns
    -------
    rate : 1D array, rate as a function of time. rate[k] is the average rate between times k-1 and k;
           rate[0] does not enter the model, and is only set by the regularization
    """
    corr = np.asarray(corr, dtype=float)
    lags = np.asarray(lags, dtype=int)
    n_lag, n_t = corr.shape
    model, max_dr = corr_model(z_profile, beta)
    mask = _in_yrange(corr, _validate_yrange(corr_range))
    mask[:, :] &= np.isfinite(compute_displ_multilag(np.zeros(n_t), lags))  # pairs within the measurement

    # Linear fit of inverted correlations (also initial guess for the nonlinear fit)
    qdr = corr_inverter(z_profile, beta, d0, baseline)(np.where(mask, corr, np.nan))
    # LUT inversion saturates outside the monotonic part of the model: discard those data
    with np.errstate(invalid='ignore'):
        qdr[(qdr >= 0.999 * max_dr)] = np.nan
    weights = np.abs((d0 - baseline) * _model_derivative(model, qdr))
    rate_scale = _rate_scale(qdr / q, lags[:, np.newaxis] * dt)
    if (rate_guess is None or not fit_corr):
        rate_lin = fit_rate_integrals(qdr / q, lags, dt, reg_param=reg_param, reg_order=reg_order,
                                      weights=weights * q, nonneg=nonneg, rate_scale=rate_scale)
    if not fit_corr:
        rate, success = rate_lin, True
    else:
        x0 = np.asarray(rate_guess, dtype=float) if rate_guess is not None else rate_lin
        if nonneg:
            x0 = np.clip(x0, 1e-12 * rate_scale, None)
        A = integral_operator(n_t, lags, dt)
        valid = mask.ravel()
        A_valid = A[valid]
        c_valid = corr.ravel()[valid]
        n_valid = len(c_valid)
        if n_valid == 0:
            raise ValueError('No valid data to fit')
        L = _diff_operator(n_t, reg_order)
        reg_weight = np.sqrt(reg_param / max(L.shape[0], 1)) / rate_scale
        norm = 1.0 / np.sqrt(n_valid)

        def _residuals(x):
            return np.concatenate([norm * (_scale_g2m1(model(A_valid @ x, q), d0, baseline) - c_valid), reg_weight * (L @ x)])

        def _jac(x):
            gprime = q * (d0 - baseline) * _model_derivative(model, q * (A_valid @ x))
            return sparse.vstack([sparse.diags(norm * gprime) @ A_valid, reg_weight * L], format='csr')

        fit_res = optimize.least_squares(_residuals, x0, jac=_jac, bounds=((0, np.inf) if nonneg else (-np.inf, np.inf)),
                                         method='trf', tr_solver='lsmr', x_scale=rate_scale)
        rate, success = fit_res.x, fit_res.success
        if not success:
            logger.warning('fit_rate_regularized(): nonlinear fit did not converge (' + str(fit_res.message) + ')')
    if full_output:
        corr_fit = _scale_g2m1(model(compute_displ_multilag(rate, lags, dt), q), d0, baseline)
        corr_fit[~mask] = np.nan
        L = _diff_operator(n_t, reg_order)
        info = {'corr_fit': corr_fit,
                'chi2': float(np.nanmean(np.square(corr_fit - np.where(mask, corr, np.nan)))),
                'roughness': float(np.mean(np.square(L @ rate))) / rate_scale**2 if L.shape[0] > 0 else 0.0,
                'mask': mask,
                'success': bool(success)}
        return rate, info
    return rate


# --------------------------------------------------------------------------
# Monte-Carlo sampling (UNDER DEVELOPMENT)
# --------------------------------------------------------------------------

def mc_start_positions(prior_avg_params, prior_std_params, init_gauss_ball, nwalkers):
    """Random starting positions of the Monte-Carlo walkers, centered on the prior averages

    Parameters
    ----------
    prior_avg_params, prior_std_params : prior averages and standard deviations, one per parameter
    init_gauss_ball : spread of the walkers, relative to the prior averages, or to the prior standard
                deviations for parameters whose prior average is 0 (e.g. the baseline): emcee needs
                walkers that do not all start at the same value
    nwalkers : number of walkers

    Returns
    -------
    2D array (walker, parameter)
    """
    prior_avg_params = np.asarray(prior_avg_params, dtype=float)
    scale = np.where(prior_avg_params != 0, prior_avg_params, np.asarray(prior_std_params, dtype=float))
    return prior_avg_params + init_gauss_ball * np.random.randn(nwalkers, len(prior_avg_params)) * scale

def log_prior_corr(param_guess, prior_avg_params, prior_std_params, reg_param):
    """
    returns log of prior probability distribution

    Parameters:
        param_guess: guess for parameters (array of length N+2):
                    param_guess[0] will be the guess for d0
                    param_guess[1] will be the guess for baseline
                    param_guess[2:] will be v(t) (array of length N)
        prior_avg_params: prior average parameters
        prior_std_params: prior standard deviation on parameters
        reg_param : regularization parameter penalizing fluctuations on v(t)
    """
    if reg_param<=0:
        res = 0
    else:
        v_gradgrad = np.diff(np.diff(param_guess[2:]))
        res = -reg_param * np.nanmean(np.square(v_gradgrad))/np.nanmean(param_guess[2:])**2
    if prior_avg_params is not None:
        chi_square = np.nansum(np.true_divide(np.square(np.subtract(param_guess, prior_avg_params)),\
                                              np.square(prior_std_params)))
        constant = np.nansum(np.log(np.true_divide(1.0, np.sqrt(np.multiply(2.0*np.pi,np.square(prior_std_params))))))
        res += constant - 0.5*chi_square
    return res

def log_likelihood_corr(param_guess, corr_func, obs_corr, obs_err, lagtimes, dt, q):
    """
    returns log of likelihood

    Parameters:
        param_guess: guess for parameters (array of length N+2):
                    param_guess[0] will be the guess for d0
                    param_guess[1] will be the guess for baseline
                    param_guess[2:] will be v(t) (array of length N)
        corr_func: function to compute correlations from displacements
        obs_corr: observed g2(t, tau)-1 for M delays tau (matrix M x N)
        obs_err: uncertainties on correlations (matrix M x N)
        lagtimes: time delays, in samples
        dt: time between samples
        q: scattering vector (float)
    """
    # Displacement matrix
    cur_corr = corr_func(compute_displ_multilag(param_guess[2:], lagtimes, dt), q, param_guess[0], param_guess[1])
    # Chi square = Residual/Variance (must use nansum, there are NaNs in the displacement matrix)
    chi_square = np.nansum(np.true_divide(np.square(np.subtract(cur_corr, obs_corr)), np.square(obs_err)))
    # This constant is 1/sqrt(2 pi sigma^2), the Gaussian normalization
    constant = np.nansum(np.log(np.true_divide(1.0, np.sqrt(np.multiply(2.0*np.pi,np.square(obs_err))))))
    return constant - 0.5*chi_square

def log_posterior_corr(param_guess, corr_func, obs_corr, obs_err, avg_params, std_params, lagtimes, dt, q, reg_param=0):
    """
    returns log of posterior probability distribution
    """
    return log_prior_corr(param_guess, avg_params, std_params, reg_param) +\
            log_likelihood_corr(param_guess, corr_func, obs_corr, obs_err, lagtimes, dt, q)

def corr_std_calc(corr, baseline=0.1, rolloff=0.15, exponent=1.0):
    """Function calculating uncertainty on correlation values
        To prevent low correlations (more affected by noise on baseline and
        spontaneous decorrelation) from dominating the signal, which is
        only mildly dependent on low correlations, introduce an exponential
        increase of uncertainties beyond a rolloff correlation
    """
    # Need to clip here and there to avoid numerical overflow and runtime warnings
    corr_clip = np.clip(corr, a_min=1e-6, a_max=1-1e-6)
    return baseline*np.exp(np.clip(np.power(np.true_divide(rolloff, corr_clip), exponent), a_min=-10, a_max=10))

def mc_sample_rates(corr, lags, dt, rate_prior, corr_prior, init_gauss_ball, nwalkers, nsteps=1000, z_profile='Parabolic',
                    q=1.0, beta=1.0, corr_std_func=corr_std_calc, corr_std_params={}, reg_param=0.0):
    """Samples the posterior of the rate as a function of time with a Markov Chain Monte Carlo sampler (emcee)

    WARNING: UNDER DEVELOPMENT. The parameters are d0, baseline and the rate at every time; the likelihood
    compares the correlations with g(q * compute_displ_multilag(rate, lags, dt)), with uncertainties given
    by corr_std_func. Sampling many times needs many walkers and long chains, and is slow.
    Needs the optional package emcee (pip install "DSH[mcmc]")

    Parameters
    ----------
    corr : 2D array [lag, time]: element [i, j] correlates times j and j+lags[i] (NaNs are ignored)
    lags : time delays, in samples (positive integers), one per row of corr
    dt : time between samples
    rate_prior : [prior_avg, prior_std], two arrays with one value per time
    corr_prior : [[d0_avg, base_avg], [d0_std, base_std]]
    init_gauss_ball : walkers start from random positions centered on the prior averages, with
                a relative spread given by init_gauss_ball (see mc_start_positions())
    nwalkers : number of walkers (at least twice the number of parameters, len(rate_prior[0])+2)
    nsteps : length of the Markov chains
    z_profile, q, beta : model (see corr_model())
    corr_std_func : function computing the uncertainties on correlations from the correlations
                (and the parameters corr_std_params)
    reg_param : float>=0. Regularization parameter penalizing rate fluctuations (0: no regularization)

    Returns
    -------
    sampler chain: 3D array (walker, step, parameter); parameters are d0, baseline, rate[0], rate[1], ...
    """
    emcee = sf.ImportOptional('emcee', 'emcee', 'mcmc', 'DecayRates.mc_sample_rates()')
    corr = np.asarray(corr, dtype=float)
    lags = np.asarray(lags, dtype=int)
    std_corr = corr_std_func(corr, **corr_std_params)
    prior_avg_params = np.concatenate([np.asarray(corr_prior[0], dtype=float), np.asarray(rate_prior[0], dtype=float)])
    prior_std_params = np.concatenate([np.asarray(corr_prior[1], dtype=float), np.asarray(rate_prior[1], dtype=float)])
    starting_positions = mc_start_positions(prior_avg_params, prior_std_params, init_gauss_ball, nwalkers)
    model = corr_model(z_profile, beta)[0]
    sampler = emcee.EnsembleSampler(nwalkers, len(prior_avg_params), log_posterior_corr,
                                    args=(model, corr, std_corr, prior_avg_params, prior_std_params, lags, dt, q, reg_param))
    sampler.run_mcmc(starting_positions, nsteps)
    return sampler.chain
