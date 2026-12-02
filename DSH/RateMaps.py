import os
import re
import bisect
import functools
import numpy as np
import scipy.special as ssp
from scipy import optimize
from scipy import stats
from scipy import ndimage as nd
import datetime
import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

from DSH import Config as cf
from DSH import MIfile as MI
from DSH import CorrMaps as CM
from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)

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
        obs_displ: observed g2(t, tau)-1 for M delays tau (matrix M x N)
        obs_err: uncertainties on correlations (matrix M x N)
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

def compute_displ_multilag(v, lagtimes, dt=1.0):
    """Compute discrete displacements from a velocity array and a list of lagtimes
    
    Parameters
    ----------
    v: array of instantaneous velocities (n timepoints, spaced by dt)
    lagtimes: (int) list of (positive) time delays, in units of dt (m delays)
    dt: time lag between points
    
    Returns
    -------
    dx: m x n matrix of finite displacements
    element [i,j] will be integral of v between j and j+lagtimes[i]
    if j+lagtimes[i]<len(v), it will be np.nan
    """
    res = np.ones((len(lagtimes), len(v)))*np.nan
    csums = np.cumsum(v)
    assert lagtimes.ndim==1
    for i in range(len(lagtimes)):
        res[i,:-lagtimes[i]] = dt*np.subtract(csums[lagtimes[i]:], csums[:-lagtimes[i]])
    return res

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

def _corr_model(zProfile='Parabolic', beta=1.0):
    """Model for correlation data

    Parameters
    ----------
    zProfile : 'Parabolic'|'Affine'|'StrExp' (case insensitive)
    beta : stretching exponent (only used if zProfile=='StrExp')

    Returns
    -------
    model : function model(displ, q, d0=1.0, baseline=0) giving g2-1 for given displacements
    max_dr : q*displ until which the model decreases monotonically
             (truncated before the first minimum for 'Parabolic' and 'Affine',
             where g2-1 decays to 1e-4 for 'StrExp')
    """
    if (str(zProfile).upper()=='PARABOLIC'):
        return g2m1_parab, 4.5
    elif (str(zProfile).upper()=='AFFINE'):
        return g2m1_affine, 2.55
    elif (str(zProfile).upper()=='STREXP'):
        if not beta > 0:
            raise ValueError('Stretching exponent beta must be positive (' + str(beta) + ' given)')
        return functools.partial(g2m1_strexp, beta=beta), _strexp_max_dr(beta)
    else:
        raise ValueError(str(zProfile) + ' z profile not implemented yet. Available models: Parabolic, Affine, StrExp')

def g2m1_sample(zProfile='Parabolic', q=1.0, d0=1.0, baseline=0.0, sample_dr=None, max_dr=None, step_dr=0.001, beta=1.0):
    """Generate a lookup table for inverting correlation function
        to give the dot product q*dr, where q is the scattering vector
        and dt is the displacement cumulated over time delay tau and
        projected along q
        NOTE: by default displacements are sorted in descending order, and truncated so that
            correlations are increasing monotonically, to use _invert_monotonic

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
    model, def_max_dr = _corr_model(zProfile, beta)
    if max_dr is None:
        max_dr = def_max_dr
    if sample_dr is None:
        dr_g = np.zeros([2,int(max_dr/step_dr)])
        dr_g[0] = np.linspace(max_dr, step_dr, num=dr_g.shape[1])
        dr_g[1] = model(dr_g[0], q, d0, baseline)
    else:
        dr_g = model(sample_dr, q, d0, baseline)
    return dr_g

def invert_monotonic(data, _lut, overflow_to_nan=False):
    """Invert monotonic function based on a lookup table
        NOTE: data in the lookup table are supposed to be sorted such that
        the second column (the y axis) is sorted in ascending order
    
    Parameters
    ----------
    data: 1D array of correlation to be converted to displacements
    _lut: lookup table for inversion
    overflow_to_nan : if true, set all elements outside the LUT range to nan
    """
    res = np.ones_like(data)*np.nan
    xmin, xmax = np.min(_lut[0]), np.max(_lut[0])
    for i in range(len(data)):
        if not np.isnan(data[i]):
            if not (overflow_to_nan and (data[i]<xmin or data[i]>xmax)):
                index = bisect.bisect_left(_lut[1], data[i])
                res[i] = _lut[0][min(index, len(_lut[0])-1)]
    return res

def _corr_inverter(zProfile='Parabolic', beta=1.0):
    """Returns a function converting an array of correlation data into q*displacements"""
    if (str(zProfile).upper()=='STREXP'):
        _corr_model(zProfile, beta) # validates beta
        return functools.partial(invert_strexp, beta=beta)
    else:
        qdr_g = g2m1_sample(zProfile=zProfile)
        return functools.partial(invert_monotonic, _lut=qdr_g, overflow_to_nan=True)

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

def _validate_process_options(method, fit_corr, fit_yrange):
    """Checks options of RateMaps.ProcessMultiPixel(): returns method (lowercase) and fit_yrange (validated)"""
    method = str(method).lower()
    if method not in ['linfit', 'lstsq', 'lstsq_wint', 'mean']:
        raise ValueError('Unknown method ' + str(method) + '. Available methods: linfit, lstsq, lstsq_wint, mean')
    if (fit_corr and method == 'mean'):
        raise ValueError('method="mean" (average of point-wise slopes of displacements) cannot be used with fit_corr=True')
    return method, _validate_yrange(fit_yrange)

def _validate_yrange(yrange):
    if yrange is None:
        return None
    try:
        if len(yrange) != 2:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError('fit_yrange must be None or a couple of values [min, max] (' + str(yrange) + ' given)')
    return [None if (v is None or not np.isfinite(v)) else float(v) for v in yrange]

def fit_rate_corr(dt, corr, model, q=1.0, offset=0.0, max_dr=4.5, n_grid=40):
    """Nonlinear least-squares fit of correlation data at different time delays
        with the model g2-1 = model(rate * dt + offset, q)

    This is the same model of the linear fit of displacements dr = rate * dt + offset
    performed by RateMaps on correlations inverted into displacements,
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

def NearestReplace(data, invalid=None):
    """
    Replace the value of invalid 'data' cells (indicated by 'invalid') 
    by the value of the nearest valid data cell

    Parameters
    ----------
    data:    numpy array of any dimension
    invalid: a binary array of same shape as 'data'. 
             data value are replaced where invalid is True
             If None (default), use: invalid  = np.isnan(data)

    Returns
    -------
    Return a filled array. 
    """    
    data = np.asarray(data)
    if invalid is None: invalid = np.isnan(data)
    ind = nd.distance_transform_edt(invalid, return_distances=False, return_indices=True)
    return data[tuple(ind)]

# Names of output files and configuration sections when RateMaps was called VelMaps (up to version 1.1).
# They are still read (with a warning), so that older analysis folders and configuration files can be used
_LEGACY_SECTION = {'ratemap_parameters':'velmap_parameters', 'ratemap_metadata':'velmap_metadata'}
_LEGACY_CONFIG = 'VelMapsConfig.ini'
_LEGACY_PREFIX = '_vMap'

def _get_kw_from_config(conf=None, section='ratemap_parameters'):
    # Read options for rate calculation from DSH.Config object
    if (conf is not None and not conf.HasSection(section) and conf.HasSection(_LEGACY_SECTION.get(section, ''))):
        logger.warning('Configuration section [{0}] not found: reading [{1}] instead, its name before VelMaps was renamed RateMaps. '
                       'Please rename the section to [{0}]'.format(section, _LEGACY_SECTION[section]))
        section = _LEGACY_SECTION[section]
    def_kw = {'z_profile':'Parabolic',\
               'beta':1.0,\
               'q_value':1.0,\
               't_range':None,\
               'lag_range':None,\
               'signed_lags':False,\
               'symm_only':True,\
               'consec_only':True,\
               'max_holes':0,\
               'mask_opening':None,\
               'conservative_cutoff':0.3,\
               'generous_cutoff':0.15,\
               'method':'linfit',\
               'fit_corr':False,\
               'fit_yrange':None}
    if (conf is None):
        return def_kw
    else:
        return {'z_profile':conf.Get(section, 'z_profile', def_kw['z_profile'], str),\
               'beta':conf.Get(section, 'beta', def_kw['beta'], float),\
               'q_value':conf.Get(section, 'q_value', def_kw['q_value'], float),\
               't_range':conf.Get(section, 't_range', def_kw['t_range'], int),\
               'lag_range':conf.Get(section, 'lag_range', def_kw['lag_range'], int),\
               'signed_lags':conf.Get(section, 'signed_lags', def_kw['signed_lags'], bool),\
               'symm_only':conf.Get(section, 'symm_only', def_kw['symm_only'], bool),\
               'consec_only':conf.Get(section, 'consec_only', def_kw['consec_only'], bool),\
               'max_holes':conf.Get(section, 'max_holes', def_kw['max_holes'], int),\
               'mask_opening':conf.Get(section, 'mask_opening', def_kw['mask_opening'], int),\
               'conservative_cutoff':conf.Get(section, 'conservative_cutoff', def_kw['conservative_cutoff'], float),\
               'generous_cutoff':conf.Get(section, 'generous_cutoff', def_kw['generous_cutoff'], float),\
               'method':conf.Get(section, 'method', def_kw['method'], str),\
               'fit_corr':conf.Get(section, 'fit_corr', def_kw['fit_corr'], bool),\
               # No cast: bounds can be None (e.g. [None, 0.9]). Values are validated by _validate_yrange()
               'fit_yrange':_validate_yrange(conf.Get(section, 'fit_yrange', def_kw['fit_yrange']))}

def LoadFromConfig(ConfigFile, outFolder=None):
    """Loads a RateMaps object from a config file like the one exported with RateMaps.ExportConfig()
    (RateMapsConfig.ini, which also contains the configuration of the correlation maps)

    Parameters
    ----------
    ConfigFile : full path of the config file to read
    outFolder : folder containing rate and correlation maps.
                if None, the value from the config file will be used
                if not None, the value from the config file will be discarded

    Returns
    -------
    a RateMaps object with an "empty" image MIfile (containing metadata but no actual image data)

    NOTE: configuration files written by earlier versions (also VelMapsConfig.ini) do not contain the configuration
    of the correlation maps: it is then read from CorrMapsConfig.ini, in outFolder or in the folder of ConfigFile
    """
    config = cf.Config(ConfigFile)
    vmap_kw = _get_kw_from_config(config)
    cmaps_config = ConfigFile
    if not (config.HasSection('kernel') or config.HasSection(CM.COARSEGRAIN_SECTION)):
        cmaps_folder = outFolder if outFolder is not None else os.path.dirname(os.path.abspath(ConfigFile))
        cmaps_config = os.path.join(cmaps_folder, 'CorrMapsConfig.ini')
        if not os.path.isfile(cmaps_config):
            raise IOError('{0} has no configuration of the correlation maps, and {1} was not found'.format(ConfigFile, cmaps_config))
        logger.info('{0} has no configuration of the correlation maps: reading it from {1}'.format(ConfigFile, cmaps_config))
    return RateMaps(CM.LoadFromConfig(cmaps_config, outFolder), **sf.filter_kwdict_funcparams(vmap_kw, RateMaps.__init__))

def _compute_pixel_block(job):
    """Computes the rate maps of a block of consecutive pixels: worker of RateMaps.ComputeMultiproc()

    It runs in a separate process, so it only gets data that can be sent there (no open files):
    it loads its own CorrMaps and RateMaps, and saves the result in its own file.

    Parameters
    ----------
    job : dict with
          'corrmaps_config', 'out_folder' : configuration file and folder of the correlation maps
          'init_kw' : parameters of RateMaps.__init__() (z_profile, q_value, t_range, beta)
          'px_start', 'num_px' : first pixel (index in row-major order) and number of pixels of the block
          'px_per_chunk' : pixels processed at a time (None: the whole block)
          'file_suffix' : the output is saved in _rateMap<file_suffix>.dat, RateMapsConfig<file_suffix>.ini
          'process_kw' : parameters of RateMaps.ProcessMultiPixel()

    Returns
    -------
    name of the output file, computation time (s)
    """
    start_time = time.time()
    corr_maps = CM.LoadFromConfig(job['corrmaps_config'], job['out_folder'])
    rate_maps = RateMaps(corr_maps, **job['init_kw'])
    rate_maps._load_metadata_from_corr()
    chunk = job['num_px'] if job['px_per_chunk'] is None else max(1, int(job['px_per_chunk']))
    res = []
    for px in range(job['px_start'], job['px_start'] + job['num_px'], chunk):
        num = min(chunk, job['px_start'] + job['num_px'] - px)
        px_loc = [int(i) for i in np.unravel_index(px, rate_maps.ImageShape())]
        res.append(rate_maps.ProcessMultiPixel([px_loc], readConsecutive=num, simpleOut=True, **job['process_kw']))
    res = np.concatenate(res, axis=0)   # [pixel, time]

    options = dict(job['init_kw'], **job['process_kw'])
    options.update({'px_start':job['px_start'], 'num_pixels':job['num_px'],
                    'px_loc':[int(i) for i in np.unravel_index(job['px_start'], rate_maps.ImageShape())], 'reshape':False})
    for key in ['t_range', 'mask_opening', 'fit_yrange']:
        if options[key] is None:
            options.pop(key)
    map_metadata = {'hdr_len':0, 'shape':[int(res.shape[0]), 1, int(res.shape[1])], 'px_format':'f',
                    'fps':rate_maps.GetFPS(), 'px_size':rate_maps.GetPixelSize()}
    out_fname = os.path.join(rate_maps.outFolder, '_rateMap' + job['file_suffix'] + '.dat')
    rate_maps.ExportConfig(os.path.join(rate_maps.outFolder, 'RateMapsConfig' + job['file_suffix'] + '.ini'), options, map_metadata)
    MI.MIfile(out_fname, map_metadata).WriteData(res)
    corr_maps.CloseMaps()
    return out_fname, time.time() - start_time

class RateMaps():
    """ Class to compute rate maps (e.g. velocity maps) from correlation maps

    For every pixel and time, correlations measured at different lag times are reduced
    to one rate (a velocity, for the 'Parabolic' and 'Affine' models).
    Output files: _rateMap.dat (rate maps), RateMapsConfig.ini (sections ratemap_parameters
    and ratemap_metadata), _rateMap_metadata.ini. When this class was called VelMaps (up to version 1.1)
    they were called _vMap.dat, VelMapsConfig.ini, velmap_parameters and velmap_metadata:
    GetMaps(), GetMIfile() and LoadFromConfig() still read them
    """

    def __init__(self, corr_maps, z_profile='Parabolic', q_value=1.0, t_range=None, beta=1.0):
        """Initialize RateMaps

        Parameters
        ----------
        corr_maps : CorrMaps object with information on available correlation maps, metadata and lag times
        z_profile :  model relating correlations to displacements (case insensitive):
                    'Parabolic': parabolic velocity profile (g2m1_parab)
                    'Affine': affine velocity profile (g2m1_affine)
                    'StrExp': stretched or compressed exponential decay (g2m1_strexp),
                              with stretching exponent beta
        q_value :    Scattering vector projected along the sample plane. Used to express velocities in meaningful dimensions
                    NOTE by Stefano : 4.25 1/um
        t_range :    restrict analysis to given time range [min, max, step].
                    if None, analyze full correlation maps
        beta :      stretching (<1) or compression (>1) exponent of the 'StrExp' model.
                    Ignored by the other models
        """

        # Raises ValueError for unknown profiles or invalid beta
        # (before storing corr_maps, which __del__ would close)
        _corr_model(z_profile, beta)

        self.corr_maps = corr_maps
        self.outFolder = corr_maps.outFolder

        self.zProfile = z_profile
        self.beta = beta
        self.qValue = q_value
        self.tRange = t_range
        
        self._loaded_metadata = False
        self._ratemaps_loaded = False
        
    def __del__(self):
        # The object may be incomplete, if __init__ raised an exception
        if hasattr(self, 'corr_maps'):
            self.corr_maps.CloseMaps()
        if hasattr(self, '_ratemaps_loaded'):
            self.CloseMaps()

    def ExportConfig(self, FileName, configDict, mapMedatada=None):
        # Export configuration
        self.confParams.Import(configDict, section_name='ratemap_parameters')
        if mapMedatada is None:
            mapMedatada = self.mapMetaData.ToDict(section='MIfile')
        self.confParams.Import(mapMedatada, section_name='ratemap_metadata')
        self.confParams.Export(FileName)

    def GetLagtimes(self):
        if not self._loaded_metadata:
            self._load_metadata_from_corr()
        return self.lagTimes.copy()
    def GetShape(self):
        return self.MapShape
    def ImageShape(self):
        return [self.MapShape[1], self.MapShape[2]]
    def ImageWidth(self):
        return self.MapShape[2]
    def ImageHeight(self):
        return self.MapShape[1]
    def ImageNumber(self):
        return self.MapShape[0]
    def GetMetadata(self):
        return self.mapMetaData.ToDict(section='MIfile').copy()
    def GetFPS(self):
        return self.mapMetaData.Get('MIfile', 'fps', 1.0, float)
    def GetPixelSize(self):
        return self.mapMetaData.Get('MIfile', 'px_size', 1.0, float)
    def GetPixelFormat(self):
        return self.mapMetaData.Get('MIfile', 'px_format', 'f', str)
    
    def GetMaps(self):
        """Searches for MIfile rate maps (_rateMap.dat and RateMapsConfig.ini, or the files saved by VelMaps)
        
        Returns
        -------
        vmap_config: configuration file for rate maps
        vmap_mifiles: rate maps mifile
        """    
                
        if not self._ratemaps_loaded:

            assert os.path.isdir(self.outFolder), 'Rate map folder ' + str(self.outFolder) + ' not found.'
            config_fname = os.path.join(self.outFolder, 'RateMapsConfig.ini')
            vmap_fname = os.path.join(self.outFolder, '_rateMap.dat')
            meta_section = 'ratemap_metadata'
            if (not os.path.isfile(config_fname) and os.path.isfile(os.path.join(self.outFolder, _LEGACY_CONFIG))):
                logger.warning('RateMapsConfig.ini not found in {0}: reading rate maps saved by VelMaps ({1}, {2}.dat)'.format(self.outFolder, _LEGACY_CONFIG, _LEGACY_PREFIX))
                config_fname = os.path.join(self.outFolder, _LEGACY_CONFIG)
                vmap_fname = os.path.join(self.outFolder, _LEGACY_PREFIX + '.dat')
                meta_section = _LEGACY_SECTION[meta_section]
            assert os.path.isfile(config_fname), 'Configuration file ' + str(config_fname) + ' not found'
            self.conf_vmaps = cf.Config(config_fname)
            assert os.path.isfile(vmap_fname), 'Rate map file ' + str(vmap_fname) + ' not found'
            self.vmap_mifile = MI.MIfile(vmap_fname, self.conf_vmaps.ToDict(section=meta_section))
            self._ratemaps_loaded = True
        
        return self.conf_vmaps, self.vmap_mifile
    
    def CloseMaps(self):
        if self._ratemaps_loaded:
            self.vmap_mifile.Close()
            self.vmap_mifile = None
            self._ratemaps_loaded = False        

    def ComputeMultiproc(self, numProcesses, px_per_chunk=None, signed_lags=False, symm_only=False, consec_only=True,\
                          max_holes=0, mask_opening=None, conservative_cutoff=0.3, generous_cutoff=0.15,\
                          method='lstsq', assemble_after=True, fit_corr=False, fit_yrange=None):
        """Computes rate maps in parallel, splitting the pixels among several processes

        Every process gets a block of consecutive pixels (row-major order) and a description of the analysis
        that can be sent to another process (no open files): it loads its own CorrMaps from CorrMapsConfig.ini
        and its own RateMaps, and saves its rates in _rateMap_XX.dat, with RateMapsConfig_XX.ini.
        AssembleMultiproc() then puts them together in the same files written by Compute().
        This works with the 'spawn' start method of multiprocessing (Windows, macOS): scripts that call
        ComputeMultiproc() must protect their main code with  if __name__ == '__main__':

        Parameters
        ----------
        numProcesses :   number of processes (pixels are split in this many blocks)
        px_per_chunk :   number of pixels processed by each process at a time (limits memory use).
                         If None, every process processes its whole block at once
        assemble_after : if True, assemble the output of all processes (see AssembleMultiproc())
                         and remove the partial files. If False, partial files are left for a later
                         call of AssembleMultiproc()
        other parameters: see ProcessMultiPixel()

        Returns
        -------
        rate maps [time, pixel] (pixels in row-major order), as Compute(), if assemble_after==True
        None otherwise
        """

        # Check options here, not in the worker processes
        method, fit_yrange = _validate_process_options(method, fit_corr, fit_yrange)
        self._load_metadata_from_corr()
        corrmaps_config = os.path.join(self.corr_maps.outFolder, 'CorrMapsConfig.ini')
        # Coarse-grained maps: always (re)written, the processes find the maps and their time step there
        if (isinstance(self.corr_maps, CM.CoarseGrainedCorrMaps) or not os.path.isfile(corrmaps_config)):
            self.corr_maps.ExportConfiguration()

        tot_num_px = self.ImageHeight()*self.ImageWidth()
        blocks = [b for b in np.array_split(np.arange(tot_num_px), max(1, int(numProcesses))) if len(b) > 0]
        jobs = []
        for pid, block in enumerate(blocks):
            jobs.append({'corrmaps_config' : corrmaps_config,
                         'out_folder' : self.corr_maps.outFolder,
                         'init_kw' : {'z_profile':self.zProfile, 'q_value':self.qValue, 't_range':self.tRange, 'beta':self.beta},
                         'px_start' : int(block[0]),
                         'num_px' : len(block),
                         'px_per_chunk' : px_per_chunk,
                         'file_suffix' : '_' + str(pid).zfill(2),
                         'process_kw' : {'signed_lags':signed_lags, 'symm_only':symm_only, 'consec_only':consec_only,
                                         'max_holes':max_holes, 'mask_opening':mask_opening,
                                         'conservative_cutoff':conservative_cutoff, 'generous_cutoff':generous_cutoff,
                                         'method':method, 'fit_corr':fit_corr, 'fit_yrange':fit_yrange}})

        start_time = time.time()
        logger.info('Multiprocess RateMaps computation started: {0} pixels split in {1} processes'.format(tot_num_px, len(jobs)))
        with ProcessPoolExecutor(max_workers=len(jobs)) as executor:
            futures = [executor.submit(_compute_pixel_block, job) for job in jobs]
            for job, fut in zip(jobs, futures):
                fname, elapsed = fut.result()
                logger.debug('Pixels {0} to {1} saved in {2} ({3:.1f} s)'.format(job['px_start'], job['px_start']+job['num_px']-1, fname, elapsed))
        logger.info('Multiprocess RateMaps computation completed in {0:.1f} s'.format(time.time()-start_time))

        if assemble_after:
            return self.AssembleMultiproc()
        else:
            return None

    def AssembleMultiproc(self, outFileName=None, out_folder=None, cleanup=True):
        """Assembles the output of ComputeMultiproc() (_rateMap_XX.dat, RateMapsConfig_XX.ini)
        in the files written by Compute() for whole maps:
        rate maps [time, pixel] in outFileName (metadata in RateMapsConfig.ini, section ratemap_metadata),
        with metadata [time, row, column] in <outFileName without extension>_metadata.ini

        Parameters
        ----------
        outFileName : full path of the output file. If None, it will be '_rateMap.dat' in out_folder
        out_folder : folder where to search for partial rate maps to assemble and where to save final output
                     if None, self.outFolder will be used
        cleanup : if True, remove the partial files once assembled

        Returns
        -------
        rate maps [time, pixel] (pixels in row-major order), as Compute()
        """
        self._load_metadata_from_corr()
        if (out_folder is None):
            out_folder = self.outFolder
        if (outFileName is None):
            outFileName = os.path.join(out_folder, '_rateMap.dat')
        logger.info('RateMaps.AssembleMultiproc() procedure started, saving to ' + str(outFileName))

        parts = []
        for fname in os.listdir(out_folder):
            match = re.match(r'^_rateMap_(\d+)\.dat$', fname)
            if match:
                config_fname = os.path.join(out_folder, 'RateMapsConfig_' + match.group(1) + '.ini')
                if not os.path.isfile(config_fname):
                    raise IOError('Metadata file ' + str(config_fname) + ' of partial rate map ' + str(fname) + ' not found.')
                part_conf = cf.Config(config_fname)
                parts.append((part_conf.Get('ratemap_parameters', 'px_start', None, int), os.path.join(out_folder, fname), config_fname, part_conf))
        if len(parts) == 0:
            raise IOError('No partial rate maps (_rateMap_XX.dat) found in ' + str(out_folder))
        parts.sort(key=lambda p: p[0])

        tot_num_px = self.ImageHeight()*self.ImageWidth()
        next_px, part_data = 0, []
        for px_start, fname, config_fname, part_conf in parts:
            if px_start != next_px:
                raise ValueError('Partial rate maps in {0} do not cover all pixels: {1} starts at pixel {2} instead of {3}'.format(out_folder, fname, px_start, next_px))
            mifile = MI.MIfile(fname, part_conf.ToDict(section='ratemap_metadata'))
            data = mifile.Read(closeAfter=True)
            part_data.append(data.reshape((data.shape[0], data.shape[-1])))
            next_px += part_data[-1].shape[0]
        if next_px != tot_num_px:
            raise ValueError('Partial rate maps in {0} cover {1} pixels instead of {2}'.format(out_folder, next_px, tot_num_px))
        res = np.concatenate(part_data, axis=0).T   # [time, pixel]

        # Same outputs as Compute() on whole maps
        options = parts[0][3].ToDict(section='ratemap_parameters')
        for key in ['px_start', 'file_suffix']:
            options.pop(key, None)
        options.update({'px_loc':[0, 0], 'num_pixels':tot_num_px, 'reshape':True})
        map_metadata = dict(parts[0][3].ToDict(section='ratemap_metadata'), shape=[int(res.shape[0]), 1, int(tot_num_px)])
        self.ExportConfig(os.path.join(out_folder, 'RateMapsConfig.ini'), options, map_metadata)
        MI.MIfile(outFileName, map_metadata).WriteData(res)
        cf.ExportDict(dict(map_metadata, shape=[int(res.shape[0]), int(self.ImageHeight()), int(self.ImageWidth())]),
                      os.path.splitext(outFileName)[0] + '_metadata.ini', section_name='MIfile')

        if cleanup:
            for _, fname, config_fname, _ in parts:
                os.remove(fname)
                os.remove(config_fname)
        return res

    def Compute(self, pxLoc=[0,0], numPixels=-1, tRange=None, file_suffix='', signed_lags=False, symm_only=False, consec_only=True,\
                          max_holes=0, mask_opening=None, conservative_cutoff=0.3, generous_cutoff=0.15,\
                          method='lstsq', silent=True, mapReshape=True, MIfile_out=None, corrTT=None,\
                          fit_corr=False, fit_yrange=None):
        """Computes rate maps (e.g. velocity maps)

        Parameters
        ----------
        pxLoc:        [row_index, col_index] coordinates of first pixel to be analyzed
        numPixels :   Number of consecutive pixels to process starting from each pxLoc
                      if >1 the output will still be a 3D array, but the first dimension will be
                      len(pxLoc) x readConsecutive.
                      if <0 numPixels will be set to the total number of pixels per image
        tRange :      time range. If None, self.tRange will be used. Use None for single process computation
                      Set it to subset of total images for multiprocess computation
        file_suffix : suffix to be appended to filename to differentiate output from multiple processes
        silent :      bool. If set to False, procedure will print to output every time steps it goes through.
                      otherwise, it will run silently
        mapReshape :  if True, output will have the form (time, space). if false, it will be (space, time)
        MIfile_out :  MIfile for writing (appending) output. If None, new file will be created
        other parameters (signed_lags, ..., method, fit_corr, fit_yrange): see ProcessMultiPixel()

        Returns
        -------
        res_3D : 3D rate map
        """

        start_time = time.time()
        logger.info(file_suffix + ' -- Start RateMaps.Compute()...')
        if not silent:
            print(file_suffix + ' -- Start computing rate maps...')

        self._load_metadata_from_corr()

        if (tRange is None):
            tRange = self.tRange
            out_fps = self.GetFPS()
        else:
            tRange = self.cmap_mifiles[1].Validate_zRange(tRange)
            out_fps = self._corrFPS * 1.0/tRange[2]
        if (tRange is None):
            numFrames = self.ImageNumber()
        else:
            numFrames = len(list(range(*tRange)))
        if (numPixels < 0):
            numPixels = self.ImageHeight()*self.ImageWidth()
        if mapReshape:
            _MapShape = (numFrames, 1, numPixels)
        else:
            _MapShape = (numPixels, 1, numFrames)
        
        if MIfile_out is None:
            vmap_options = {
                    'z_profile' : self.zProfile,
                    'beta' : self.beta,
                    'q_value' : self.qValue,
                    'px_loc' : list(pxLoc),
                    'num_pixels' : numPixels,
                    'signed_lags' : signed_lags,
                    'symm_only' : symm_only,
                    'consec_only' : consec_only,
                    'max_holes' : max_holes,
                    'conservative_cutoff' : conservative_cutoff,
                    'generous_cutoff' : generous_cutoff,
                    'method' : method,
                    'fit_corr' : fit_corr,
                    'reshape' : mapReshape,
                    }
            if (mask_opening is not None):
                vmap_options['mask_opening'] = mask_opening
            if (fit_yrange is not None):
                vmap_options['fit_yrange'] = list(fit_yrange)
            if (tRange is not None):
                vmap_options['t_range'] = list(tRange)

            mapMedatada = {
                    'hdr_len' : 0,
                    'shape' : list(_MapShape),
                    'px_format' : self.GetPixelFormat(),
                    'fps' : out_fps,
                    'px_size' : self.GetPixelSize()
                    }

            config_fname = 'RateMapsConfig' + str(file_suffix) + '.ini'
            self.ExportConfig(os.path.join(self.outFolder, config_fname), vmap_options, mapMedatada)


        # Prepare memory
        vmap = self.ProcessMultiPixel(pxLoc=[pxLoc], readConsecutive=numPixels, tRange=tRange, signed_lags=signed_lags,\
                                      symm_only=symm_only, consec_only=consec_only, max_holes=max_holes, mask_opening=mask_opening,\
                                      conservative_cutoff=conservative_cutoff, generous_cutoff=generous_cutoff,\
                                      method=method, simpleOut=True, corrTT=corrTT, fit_corr=fit_corr, fit_yrange=fit_yrange)
        if mapReshape:
            vmap = np.swapaxes(vmap, 0, 1)
        
        if MIfile_out is None:
            mifile_name = '_rateMap' + str(file_suffix) + '.dat'
            MIfile_out = MI.MIfile(os.path.join(self.outFolder, mifile_name), mapMedatada)
            if mapReshape and list(pxLoc) == [0, 0] and numPixels == self.ImageHeight()*self.ImageWidth():
                # whole maps, pixels in row-major order: metadata as [time, row, column], as written
                # by AssembleMultiproc(), for CalcDisplacements() and CalcGradients()
                cf.ExportDict(dict(mapMedatada, shape=[int(numFrames), int(self.ImageHeight()), int(self.ImageWidth())]),
                              os.path.join(self.outFolder, '_rateMap' + str(file_suffix) + '_metadata.ini'), section_name='MIfile')
            closeAfter = True
            appendMode = False
            logger.debug('No output MIfile passed to RateMaps.Compute(): new MIfile ' + str(mifile_name) + ' created, will be closed after exporting data.')
        else:
            closeAfter = False
            appendMode = True
            logger.debug('Output MIfile passed to RateMaps.Compute(), with filename ' + str(MIfile_out.FileName) +\
                          ' Data will be appended and file handle will not be closed afterwards')
            
        MIfile_out.WriteData(vmap, closeAfter=closeAfter, appendMode=appendMode)
        logger.debug('Velocity maps of shape ' + str(vmap.shape) + ' written to MIfile ' + str(MIfile_out.FileName) +\
                      ' MIfile.IsOpenWriting()==' + str(MIfile_out.IsOpenWriting()))
        
        logger.info(file_suffix + ' -- RateMaps.Compute() completed in {0:.1f} seconds!'.format(time.time()-start_time))
        if not silent:
            print(file_suffix + ' -- Procedure completed in {0:.1f} seconds!'.format(time.time()-start_time))
            
        return vmap

    def ProcessMultiPixel(self, pxLoc, readConsecutive=1, tRange=None, signed_lags=False, symm_only=False, consec_only=True,\
                          max_holes=0, mask_opening=None, conservative_cutoff=0.3, generous_cutoff=0.15,\
                          method='lstsq', simpleOut=True, corrTT=None, fit_corr=False, fit_yrange=None):
        """Computes rate(t) (e.g. velocity) for one or more pixels

        For every time, correlations at different lag times are reduced to one rate.
        By default (fit_corr=False), correlations are converted into displacements dr (inverting
        the model chosen with z_profile), and the rate is the slope of a linear fit of dr as a
        function of the time delay dt. With fit_corr=True, the inversion is skipped, and
        correlations are directly fitted with model(rate*dt + offset), which is the same
        linear model, with the residuals minimized on correlations instead of displacements

        Parameters
        ----------
        pxLoc: [row_index, col_index] coordinates (or list of coordinates) of pixel(s) to be analyzed
        readConsecutive : positive integer. Number of consecutive pixels to process starting from each pxLoc
                    if >1 the output will still be a 3D array, but the first dimension will be
                    len(pxLoc) x readConsecutive
        tRange : time range. If None, self.tRange will be used. Use None for single process computation
                Set it to subset of total images for multiprocess computation
        signed_lags : if True, lagtimes will have a positive or negative sign according to whether
                    the current time is the first one or the second one correlated
                    In this case, displacements will also be assigned the same sign as the lag
                    otherwise, we will work with absolute values only
                    Working with absolute values will "flatten" the linear fits, reducing slopes and increasing intercepts
                    It does a much better job accounting for noise contributions to corr(tau->0)
                    if signed_lags==False, the artificial correlation value at lag==0 will not be processed
                    (it is highly recommended to set signed_lags to False)
        symm_only : only considers time delays for which both positive and negative data are available.
                    If symm_only==True, v(t) is evaluated using data actually centered on t
        consec_only : if True only select sorrelation chunk with consecutive True value of the mask around tau=0
                    Note: it is highly recommended to use consec_only==True
        max_holes : integer, only used if consecutive_only==True.
                    Largest hole to be ignored before chunk is considered as discontinued
        mask_opening : None or integer > 1.
                    if not None, apply binary_opening to the mask for a given pixel as a function of lagtime
                    This removes thresholding noise by removing N-lag-wide unmasked domains where N=mask_opening_range
        conservative_cutoff : only consider correlation data above this threshold value
        generous_cutoff : when correlations above conservative_cutoff are not enough for linear fitting,
                    include first lagtimes provided correlation data is above this more generous threshold
                    Note: for parabolic profiles, the first correlation minimum is 0.083,
                    the first maximum after that is 0.132. Don't go below that!
        method : 'linfit'|'lstsq'|'lstsq_wint'|'mean'
                    'linfit', 'lstsq_wint': fit with an intercept (displacement at zero delay)
                    'lstsq': fit without intercept
                    'mean': average of the slopes dr/dt of single data points (not available with fit_corr=True)
                    With fit_corr=True, 'linfit' and 'lstsq_wint' give the same rates, and only differ in fit errors
        corrTT :    correlation timetrace. If None it will be loaded from CorrMaps.GetCorrTimetrace()
        fit_corr :  if False, fit displacements obtained by inverting correlations (see above).
                    if True, skip the inversion and fit correlations with a nonlinear least-squares fit
        fit_yrange : None or [min, max]. If set, only fit data in this range. min or max can be None (no bound)
                    if fit_corr==False, range of displacements (absolute values, in units of 1/q_value)
                    if fit_corr==True, range of correlation values
                    The range restricts the data selected with conservative_cutoff and generous_cutoff

        Returns
        -------
        vel : 2D array (pixel, time) with rates (e.g. velocities)
        if simpleOut==False:
            interc : 2D array (pixel, time) with intercepts of linear fits
                    (fitted offsets, if fit_corr==True)
            verr : 2D array (pixel, time) with errors
                    - if method == linfit, this will contain error on slopes
                    - if method == lstsq or lstsq_wint, this will contain the sum of squared fit residuals
                      (on correlations, if fit_corr==True)
                    - if method == mean, this will contain the standard deviation of point-wise slopes
            mask : 3D array (pixel, tau, t) with datapoints actually used in the fits
        """

        method, fit_yrange = _validate_process_options(method, fit_corr, fit_yrange)

        self._load_metadata_from_corr()

        if tRange is None:
            tRange = self.tRange

        # Load correlation data. Set central row (d0) to ones and set zero correlations to NaN
        if corrTT is None:
            corr_data, _, lagList, lagFlip = self.corr_maps.GetCorrTimetrace(pxLoc, zRange=tRange, lagFlip='BOTH',\
                                                          returnCoords=True, squeezeResult=False, readConsecutive=readConsecutive, skipGet=True)
        else:
            corr_data, _, lagList, lagFlip = corrTT[0], corrTT[1], corrTT[2], corrTT[3]


        lagList = np.asarray(lagList)
        lagFlip = np.broadcast_to(np.asarray(lagFlip, dtype=bool), lagList.shape)
        # Lagtimes are in image units
        lag_dt = 1.0/self._imgFPS
        # Zero lag: flipped lags come first (descending), then the others (ascending, from 0).
        # Correlation maps without lag 0 (d0 not saved, or not coarse-grained) get it here
        zero_pos = np.flatnonzero(lagList == 0)
        if len(zero_pos) > 0:
            zero_lidx = int(zero_pos[0])
        else:
            zero_lidx = int(np.count_nonzero(lagFlip))
            corr_data = np.insert(corr_data, zero_lidx, 1.0, axis=1)
            lagList = np.insert(lagList, zero_lidx, 0)
            lagFlip = np.insert(lagFlip, zero_lidx, False)
        corr_data[:,zero_lidx,:] = np.ones_like(corr_data[:,0,:])
        corr_data[np.where(corr_data==0)]=np.nan
        if signed_lags:
            lagsign = np.ones_like(lagList, dtype=np.int8)
            lagsign[lagFlip]=-1

        # Prepare memory
        if fit_corr:
            corr_model, model_max_dr = _corr_model(self.zProfile, self.beta)
            fit_offset = method in ['linfit', 'lstsq_wint']
        else:
            corr_to_qdr = _corr_inverter(self.zProfile, self.beta)
        vel = np.zeros((corr_data.shape[0], corr_data.shape[2]))
        # Intercepts are also needed to fit points with a single lagtime (method=='linfit')
        interc = np.zeros_like(vel)

        if simpleOut:
            fiterr, use_mask = None, None
        else:
            fiterr = np.zeros_like(vel)
            use_mask = np.empty_like(corr_data, dtype=bool)

        for pidx in range(vel.shape[0]):

            if simpleOut:
                cur_use_mask = np.empty_like(corr_data[0], dtype=bool)
            else:
                cur_use_mask = use_mask[pidx]

            for tidx in range(vel.shape[1]):

                # Fine tune selection of lags to include
                cur_corr = corr_data[pidx,:,tidx]
                cur_try_mask = cur_corr > conservative_cutoff
                cur_use_mask[:,tidx] = self._tunemask_pixel(cur_try_mask, zero_lidx, mask_opening, consec_only, max_holes,\
                                                            symm_only, signed_lags, corrdata=cur_corr, generous_cutoff=generous_cutoff)
                # NOTE: cur_mask is a view: changes are saved in use_mask too
                cur_mask = cur_use_mask[:,tidx]

                # Data to be fitted: correlations or displacements (unsigned)
                if fit_corr:
                    cur_y = cur_corr
                else:
                    cur_y = np.full(cur_corr.shape, np.nan)
                    cur_y[cur_mask] = np.true_divide(corr_to_qdr(cur_corr[cur_mask]), self.qValue)
                # Discard data that could not be inverted, or out of fit_yrange
                cur_mask &= _in_yrange(cur_y, fit_yrange)

                cur_dt = lagList[cur_mask] * lag_dt
                cur_y = cur_y[cur_mask]
                if signed_lags:
                    cur_dt = np.multiply(cur_dt, lagsign[cur_mask])

                if fit_corr:
                    # Nonlinear fit of correlations
                    if not fit_offset:
                        fix_offset = 0.0
                    elif (len(np.unique(cur_dt)) < 2):
                        # Not enough lags to fit the offset: as for method=='linfit',
                        # use the average of the offsets fitted at previous times
                        fix_offset = _finite_mean(interc[pidx,:tidx], default=0.0)
                    else:
                        fix_offset = None
                    slope, intercept, rss, slope_err = fit_rate_corr(cur_dt, cur_y, corr_model, q=self.qValue,\
                                                                     offset=fix_offset, max_dr=model_max_dr)
                    if method=='linfit':
                        std_err = slope_err
                    else:
                        std_err = rss
                else:
                    # Linear fit of displacements
                    cur_dr = cur_y
                    if signed_lags:
                        cur_dr = np.multiply(cur_dr, lagsign[cur_mask])

                    if (np.count_nonzero(cur_dt) == 0):
                        # No data at nonzero lag: rate cannot be determined
                        slope, intercept, std_err = np.nan, np.nan, np.nan
                    elif method=='linfit':
                        if (np.max(cur_dt)==np.min(cur_dt)):
                            intercept = _finite_mean(interc[pidx,:tidx], default=0.0)
                            slope = (np.nanmean(cur_dr)-intercept)*1.0/cur_dt[0]
                            std_err = np.nan
                        else:
                            slope, intercept, _, _, std_err = stats.linregress(cur_dt, cur_dr)
                    elif method=='lstsq':
                        # lstsq returns the slope as a 1-element array: assigning it to vel[pidx,tidx]
                        # was deprecated in NumPy 1.25, and fails with recent versions (e.g. 2.5)
                        coeffs, residuals, _, _ = np.linalg.lstsq(cur_dt[:,np.newaxis], cur_dr, rcond=None)
                        slope = coeffs[0]
                        intercept = 0
                        if len(residuals) > 0:
                            std_err = residuals[0]
                        else:
                            std_err = np.nan
                    elif method=='lstsq_wint':
                        matrix, residuals, _, _ = np.linalg.lstsq(np.vstack([cur_dt, np.ones(len(cur_dt))]).T, cur_dr, rcond=None)
                        slope = matrix[0]
                        intercept = matrix[1]
                        if len(residuals) > 0:
                            std_err = residuals[0]
                        else:
                            std_err = np.nan
                    else:
                        # Point-wise slopes are not defined at zero delay
                        nonzero_dt = cur_dt != 0
                        cur_slopes = np.true_divide(cur_dr[nonzero_dt], cur_dt[nonzero_dt])
                        slope = np.nanmean(cur_slopes)
                        intercept = 0
                        if simpleOut:
                            std_err = np.nan
                        else:
                            std_err = np.nanstd(cur_slopes)

                # Save result
                vel[pidx,tidx] = slope
                interc[pidx,tidx] = intercept
                if not simpleOut:
                    fiterr[pidx,tidx] = std_err

        if simpleOut:
            return vel
        else:
            return vel, interc, fiterr, use_mask

    def ProcessSinglePixel(self, pxLoc, tRange=None, signed_lags=False, symm_only=False, consec_only=True,\
                          max_holes=0, mask_opening=None, conservative_cutoff=0.3, generous_cutoff=0.15,\
                          method='lstsq', simpleOut=True, debugPrint=False, debugFile=None, fit_corr=False, fit_yrange=None):
        """Computes rate(t) (e.g. velocity) for one single pixel. Parameters: see ProcessMultiPixel()

        Returns
        -------
        vel : 1D array with rate as a function of time
        if simpleOut==False, also interc, verr (1D arrays) and mask (2D array, (tau, t)): see ProcessMultiPixel()
        """
        res = self.ProcessMultiPixel(pxLoc, readConsecutive=1, tRange=tRange, signed_lags=signed_lags, symm_only=symm_only,\
                                      consec_only=consec_only, max_holes=max_holes, mask_opening=mask_opening,\
                                      conservative_cutoff=conservative_cutoff, generous_cutoff=generous_cutoff,\
                                      method=method, simpleOut=simpleOut, fit_corr=fit_corr, fit_yrange=fit_yrange)
        if simpleOut:
            return res[0]
        else:
            vel, interc, fiterr, use_mask = res
            return vel[0], interc[0], fiterr[0], use_mask[0]

    def MCsamplePixel(self, pxLoc, tRange, lagTimes, dt, velPrior, corrPrior, initGaussBall, nwalkers, nsteps=1000,\
                             corrStdfunc=corr_std_calc, corrStdfuncParams={}, regParam=0.0):
        """Sample posterior landscape for one single pixel using Markov Chain Monte Carlo sampler
        
        Parameters
        ----------
        pxLoc :     [row, col] location of the pixel
        tRange :    time range
        lagTimes:   lag times, in image units
        dt:         time conversion factor between image units and physical units (e.g. seconds)
                    if <=0, it will be set to the default value given by correlation timestep and acquisition FPS
        velPrior:   [prior_avg, prior_std] list of two arrays
        corrPrior:  [[d0_avg, base_avg], [d0_std, base_std]]
        initGaussBall : start MC walkers from random positions centered on the unrefined velocities and with
                    a relative spread given by initGaussBall
        corrStdfunc : function calculating uncertainties on correlation data taking as parameters
                    the correlation themselves plus eventual additional parameters
        regParam :  float>=0. Regularization parameter penalizing velocity fluctuations.
                    Default is regParam=0.0, which means no regularization
        nwalkers :  number of MC walkers to run in parallel for MC sampling.
                    if None, it will be set to twice the degrees of freedom of the problem
        nsteps :    length of Markov chains to be generated by each walker
                    It has to be larger than burnin
        
        Returns
        -------
        sampler chain: 3D array with shape ()
        """
        
        emcee = sf.ImportOptional('emcee', 'emcee', 'mcmc', 'RateMaps.MCsamplePixel()')
        
        if (dt <= 0):
            dt = self.corr_maps.imgRange[2]/self.GetFPS()
        
        corrTimetrace = self.corr_maps.GetCorrTimetrace(pxLoc, zRange=tRange, lagList=lagTimes, lagFlip=False, returnCoords=False, squeezeResult=True)
        stdTimetrace = corrStdfunc(corrTimetrace, **corrStdfuncParams)
            
        prior_avg_params = np.asarray(corrPrior[0] + velPrior[0].tolist())
        prior_std_params = np.asarray(corrPrior[1] + velPrior[1].tolist())
        starting_positions = (1 + initGaussBall * np.random.randn(nwalkers, len(prior_avg_params))) * prior_avg_params
        
        # set up the sampler object
        sampler_corr = emcee.EnsembleSampler(nwalkers, len(prior_avg_params), log_posterior_corr,\
                                        args=(g2m1_parab, corrTimetrace, stdTimetrace, prior_avg_params, prior_std_params,\
                                              lagTimes, dt, self.qValue, regParam))
        # run the sampler
        sampler_corr.run_mcmc(starting_positions, nsteps)
        
        # return MCMC
        return sampler_corr.chain

        
    def _load_metadata_from_corr(self, lock=None, force_reload=False):
        
        sf.LockAcquire(lock)
        if (force_reload or self._loaded_metadata==False):
            
            cmap_stack = self.corr_maps.GetCorrMaps()
            # Configuration exported with the rate maps (ExportConfig): it starts from the configuration of the
            # correlation maps, so that LoadFromConfig() can load both from one file.
            # Coarse-grained maps have no CorrMapsConfig.ini of their own (one in their folder may be outdated)
            corr_config_fname = os.path.join(self.corr_maps.outFolder, 'CorrMapsConfig.ini')
            if (os.path.isfile(corr_config_fname) and not isinstance(self.corr_maps, CM.CoarseGrainedCorrMaps)):
                self.confParams = cf.Config(corr_config_fname)
            else:
                self.confParams = cf.Config()
                self.confParams.Import(self.corr_maps.GetConfiguration(), section_name=None)
            self.confParams.Import(cmap_stack.MetaData.ToDict(section=None), section_name=None)
            self.lagTimes = cmap_stack.IdxList.copy()
            # Get rid of autocorrelation data
            if (cmap_stack.MIindexes()[0]==0):
                self.cmap_mifiles = [None] + cmap_stack.MIfiles[1:]
            else:
                self.cmap_mifiles = cmap_stack.MIfiles
    
            # NOTE: first element of self.cmap_mifiles will be None instead of d0 (we don't need d0 to compute velocity maps)
            self.mapMetaData = cf.Config()
            if (len(self.cmap_mifiles) > 1):
                self.mapMetaData.Import(self.cmap_mifiles[1].GetMetadata().copy(), section_name='MIfile')
                self.MapShape = self.cmap_mifiles[1].GetShape()
                self.mapMetaData.Set('MIfile', 'shape', str(list(self.MapShape)))
                self.tRange = self.cmap_mifiles[1].Validate_zRange(self.tRange)
                # Correlation maps have one frame every imgRange[2] images (CorrMaps sets their fps accordingly),
                # while lagtimes are in image units
                self._corrFPS = self.GetFPS()
                self._imgFPS = self._corrFPS * self.corr_maps.imgRange[2]
                if (self.mapMetaData.HasOption('MIfile', 'fps')):
                    self.mapMetaData.Set('MIfile', 'fps', str(self._corrFPS * 1.0/self.tRange[2]))
            else:
                logger.warning('No correlation maps found in folder ' + str(self.corr_maps.outFolder))
                
            self._loaded_metadata = True
        sf.LockRelease(lock)
    
    
    def _tunemask_pixel(self, try_mask, lagzero_idx, mask_opening, consec_only, max_holes, symm_only, signed_lags,\
                        corrdata=None, generous_cutoff=0.0):
        """Tunes mask for pixel-by-pixel linear fit
        
        Parameters
        ----------
        try_mask : 1D boolean array. First guess for the mask
        lagzero_idx : index of zero lag (separating positive from negative time delays)
        corrdata : 1D float array, optional. Array of correlation data
                    it is used if final mask is too short, to slightly relax the correlation threshold
                    
        Returns
        -------
        use_mask : 1D boolean array. Mask to be used for linear fit
        """
        temp_mask = np.asarray(try_mask, dtype=bool)
        #print('....DEBUG: input mask has shape' + str(temp_mask.shape))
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


    def GetMIfile(self, name_prefix='_rateMap', raise_exception=True):
        """Returns rate map as MIfile [time, row, column], if found in folder
        (with metadata in name_prefix+'_metadata.ini'). Files saved by VelMaps (_vMap...) are also read
        """
        assert (os.path.isdir(self.outFolder)), 'Correlation map folder ' + str(self.outFolder) + ' not found.'
        config_fname = os.path.join(self.outFolder, name_prefix+'_metadata.ini')
        MI_fname = os.path.join(self.outFolder, name_prefix+'.dat')
        if (not os.path.isfile(config_fname) and name_prefix.startswith('_rateMap')):
            legacy_prefix = _LEGACY_PREFIX + name_prefix[len('_rateMap'):]
            if os.path.isfile(os.path.join(self.outFolder, legacy_prefix+'_metadata.ini')):
                logger.warning('{0}_metadata.ini not found in {1}: reading {2}.dat, saved by VelMaps'.format(name_prefix, self.outFolder, legacy_prefix))
                return self.GetMIfile(name_prefix=legacy_prefix, raise_exception=raise_exception)
        if not os.path.isfile(config_fname):
            if raise_exception:
                raise IOError('Configuration file ' + str(config_fname) + ' not found')
            else:
                logger.warning('Configuration file ' + str(config_fname) + ' not found')
                return None
        if not os.path.isfile(MI_fname):
            if raise_exception:
                raise IOError('MI file ' + str(MI_fname) + ' not found')
            else:
                logger.warning('MI file ' + str(MI_fname) + ' not found')
                return None
        return MI.MIfile(MI_fname, config_fname)   
    
    def RefineMC(self, cropROI=None, tRange=None, lagTimes=None, velPrior=None, priorStd=None, corrPrior=None,\
                 initGaussBall=1e-3, corrStdfunc=corr_std_calc, corrStdfuncParams={}, regParam=0.0,\
                 nwalkers=None, nsteps=1000, burnin=0, qErr=[0.16, 0.84], detailed_output=True, file_suffix=''):
        """Refine velocity map using generative modeling and MCMC sampling

        WARNING: UNDER DEVELOPMENT, NOT WORKING YET. Known problems: the likelihood and posterior of
        the detailed output are called with misplaced arguments; lagtimes are passed in seconds where
        compute_displ_multilag() expects image units; the prior is built from the whole map instead of
        one pixel; the parabolic model is used whatever z_profile. Use MCsamplePixel() on single pixels.
        
        Parameters
        ----------
        cropROI :   region to be refined [topleftx (0-based), toplefty (0-based), width, height]
                    pixels will be refined one at the time, and bigger ROI sizes will requre
                    more time but not more memory
        tRange :    time range to be refined [idx_min, idx_max, 1].
                    Currently the timestep cannot be changed, it will mess up with the likelihood calculation
        lagTimes :  list of timelags to be used for refinement.
                    if None, all available timelags shorter than tRange will be used
        velPrior :  prior guess for velocity map. If None, procedure will search for a velocity map and
                    load information from there
        priorStd :  use Gaussian prior centered in the unrefined velocities and with this standard deviation
                    if None, will use a flat improper prior
                    this is equal to setting all elements of priorStd to NaN
        corrPrior : Prior on correlation function parameters: [[d0_avg, base_avg], [d0_std, base_std]]
                    if None, the default value [[1.0, 0.0], [0.01, 0.01]] will be used
        initGaussBall : start MC walkers from random positions centered on the unrefined velocities and with
                    a relative spread given by initGaussBall
        corrStdfunc : function calculating uncertainties on correlation data taking as parameters
                    the correlation themselves plus eventual additional parameters
        regParam :  float>=0. Regularization parameter penalizing velocity fluctuations.
                    Default is regParam=0.0, which means no regularization
        nwalkers :  number of MC walkers to run in parallel for MC sampling.
                    if None, it will be set to twice the degrees of freedom of the problem
        nsteps :    length of Markov chains to be generated by each walker
                    It has to be larger than burnin
        burnin :    burning length: number of initial MC steps that need to be discarded because the
                    walker was reminiscent of the initial conditions
        qErr :      [neg_err, pos_err]: quartiles of distributions defining standard errors to be saved.
                    Default is [0.16, 0.84], corresponding to +/- 1sigma for Gaussian distributions
                    if None, no error will be output
        detailed_output : if True, the procedure will save as well:
                    - d0 and baseline for every pixel
                    - best log_likelihood, log_prior and log_posterior for every pixel
                    - mean squared error for every pixel
        file_suffix : suffix of the filename of the refined velocity map to be saved
        """
        
        warnings.warn('RateMaps.RefineMC() is still under development and does not work yet '
                      '(see its docstring). Use RateMaps.MCsamplePixel() on single pixels.', UserWarning, stacklevel=2)
        emcee = sf.ImportOptional('emcee', 'emcee', 'mcmc', 'RateMaps.RefineMC()')
        pd = sf.ImportOptional('pandas', 'pandas', 'mcmc', 'RateMaps.RefineMC()')
            
        cropROI = MI.ValidateROI(cropROI, self.ImageShape(), replaceNone=True)
        tRange = MI.Validate_zRange(tRange, self.ImageNumber(), replaceNone=True)
        assert tRange[2]==1, 'MC refinement needs to have tRange[2]==1. ' + str(tRange[2]) + ' given.'
        if lagTimes is None:
            lagTimes = self.GetLagtimes()
        lags = lagTimes.copy() # Make a copy to avoid removing elements from the original
        for cur_lag in lagTimes:
            if (cur_lag == 0 or cur_lag > (tRange[1]-tRange[0])):
                lags.remove(cur_lag)
        lags = np.asarray(np.true_divide(lags, self.GetFPS()*1.0/self.corr_maps.imgRange[2]))
        if corrPrior is None:
            corrPrior = [[1.0, 0.0], [0.01, 0.01]]
        vel_config, vel_mifile = self.GetMaps()
        if velPrior is None:
            vel_prior = vel_mifile.Read(zRange=tRange, cropROI=cropROI, closeAfter=True)
        else:
            vel_prior = velPrior
        if priorStd is None:
            vel_std = np.ones_like(vel_prior) * np.nan
        else:
            vel_std = priorStd * np.abs(vel_prior)
        
        res_vavg = np.empty_like(vel_prior)
        vmap_MetaData = {
            'hdr_len' : 0,
            'shape' : list(res_vavg.shape),
            'px_format' : 'f',
            'fps' : self.GetFPS(),
            'px_size' : self.GetPixelSize()
            }
        if qErr is not None:
            res_verr = np.empty_like(res_vavg)
        if detailed_output:
            res_mse = np.empty_like(res_vavg[0])
            res_prior = np.empty_like(res_mse)
            res_posterior = np.empty_like(res_mse)
            res_likelihood = np.empty_like(res_mse)
            res_d0 = np.empty_like(res_mse)
            res_base = np.empty_like(res_mse)
            if qErr is not None:
                res_d0_err = np.empty_like(res_mse)
                res_base_err = np.empty_like(res_mse)
        # the model has N+2 parameters: 
        # - parameter 0 will be d0, 
        # - parameter 1 will be the baseline,
        # - parameters [2:] will be the speeds
        ndim_corr = vel_prior.shape[0]+2
        
        if nwalkers is None:
            nwalkers = 2*ndim_corr
        
        # Exports analysis configuration
        conf_MCparams = {'crop_roi' : cropROI,
                         't_range' : tRange,
                         'lags' : lags,
                         'corr_prior' : corrPrior,
                         'init_gaussball' : initGaussBall,
                         'prior_std' : priorStd,
                         'corr_func' : str(corrStdfunc),
                         'regularization_param' : regParam,
                         'num_walkers' : nwalkers,
                         'num_steps' : nsteps,
                         'burnin_steps' : burnin,
                         'quantiles' : qErr,
                         'detailed_output' : detailed_output,
                         'file_suffix' : file_suffix,
                         }
        vel_config.Import(conf_MCparams, section_name='refinemc_parameters')
        vel_config.Export(os.path.join(self.outFolder, 'RateMapsConfig_RefMC' + str(file_suffix) + '.ini'))
        
        for irow in range(cropROI[1], cropROI[1]+cropROI[3]):
            for icol in range(cropROI[0], cropROI[0]+cropROI[2]):                

                corrTimetrace = self.corr_maps.GetCorrTimetrace([irow, icol], lagList=lagTimes, lagFlip=False, returnCoords=False, squeezeResult=True)
                stdTimetrace = corrStdfunc(corrTimetrace, **corrStdfuncParams)
                    
                prior_avg_params = np.asarray(corrPrior[0] + vel_prior.tolist())
                prior_std_params = np.asarray(corrPrior[1] + vel_std.tolist())
                starting_positions = (1 + initGaussBall * np.random.randn(nwalkers, len(prior_avg_params))) * prior_avg_params
                
                # set up the sampler object
                sampler_corr = emcee.EnsembleSampler(nwalkers, len(prior_avg_params), log_posterior_corr,\
                                                args=(g2m1_parab, corrTimetrace, stdTimetrace, prior_avg_params, prior_std_params,\
                                                      lagTimes, self.corr_maps.imgRange[2]/self.GetFPS(), self.qValue, regParam))
                # run the sampler
                sampler_corr.run_mcmc(starting_positions, nsteps)

                samples_corr = sampler_corr.chain[:,burnin:,:]
                # reshape the samples into a 2D array where the colums are individual time points
                traces = samples_corr.reshape(-1, ndim_corr).T
                # create a pandas DataFrame with labels.  This will come in handy 
                # in a moment, when we start using seaborn to plot our results 
                # (among other things, it saves us the trouble of typing in labels
                # for our plots)
                builder_corr_dict = {}
                builder_corr_dict['d0'] = traces[0]
                builder_corr_dict['base'] = traces[1]
                for i in range(ndim_corr-2):
                    # Take absolute value because a priori DSH only probes |v|
                    builder_corr_dict['v'+str(i)] = np.absolute(traces[i+2])
                parameter_samples_corr = pd.DataFrame(builder_corr_dict)
                
                # calculating the MAP and values can be done concisely using pandas
                if qErr is None:
                    best_params = parameter_samples_corr.quantile(0.50, axis=0).to_numpy()
                else:
                    best_params = np.empty_like(prior_avg_params)
                    q_corr = parameter_samples_corr.quantile([qErr[0],0.50,qErr[1]], axis=0)
                    best_params[0] = q_corr['d0'][0.50]
                    best_params[1] = q_corr['base'][0.50]
                    for i in range(ndim_corr-2):
                        best_params[i+2] = q_corr['v'+str(i)][0.50]
                
                # Populate output arrays
                for i in range(ndim_corr-2):
                    res_vavg[i,irow,icol] = best_params[i+2]
                    if qErr is not None:
                        res_verr[i,irow,icol] = 0.5*(q_corr['v'+str(i)][qErr[1]]-q_corr['v'+str(i)][qErr[0]])
                if detailed_output:
                    res_mse[irow,icol] = np.nanmean(np.square(np.subtract(g2m1_parab(compute_displ_multilag(best_params[2:], lags),\
                                                                                   self.qValue, best_params[0], best_params[1]),\
                                                                          corrTimetrace)))
                    res_prior[irow,icol] = log_prior_corr(best_params, prior_avg_params, prior_std_params, regParam)
                    res_likelihood[irow,icol] = log_likelihood_corr(best_params, g2m1_parab, corrTimetrace,\
                                                                  stdTimetrace, lags, self.qValue)
                    res_posterior[irow,icol] = log_posterior_corr(best_params, g2m1_parab, corrTimetrace, stdTimetrace, prior_avg_params,\
                                                                 prior_std_params, lags, self.qValue, regParam)
                    res_d0[irow,icol] = best_params[0]
                    res_base[irow,icol] = best_params[1]
                    if qErr is not None:
                        res_d0_err[irow,icol] = 0.5*(q_corr['d0'][qErr[1]]-q_corr['d0'][qErr[0]])
                        res_base_err[irow,icol] = 0.5*(q_corr['base'][qErr[1]]-q_corr['base'][qErr[0]])
                        
        # Save output files
        MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC' + str(file_suffix) + '.dat'), vmap_MetaData).WriteData(res_vavg)
        if qErr is not None:
            MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_err' + str(file_suffix) + '.dat'), vmap_MetaData).WriteData(res_verr)
        if detailed_output:
            singleimg_MetaData = {
                'hdr_len' : 0,
                'shape' : [1, res_vavg.shape[1], res_vavg.shape[2]],
                'px_format' : 'f',
                'px_size' : self.GetPixelSize()
                }
            MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_MSE' + str(file_suffix) + '.dat'), singleimg_MetaData).WriteData(res_mse)
            MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_prior' + str(file_suffix) + '.dat'), singleimg_MetaData).WriteData(res_prior)
            MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_likelihood' + str(file_suffix) + '.dat'), singleimg_MetaData).WriteData(res_likelihood)
            MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_post' + str(file_suffix) + '.dat'), singleimg_MetaData).WriteData(res_posterior)
            MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_d0' + str(file_suffix) + '.dat'), singleimg_MetaData).WriteData(res_d0)
            MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_base' + str(file_suffix) + '.dat'), singleimg_MetaData).WriteData(res_base)
            if qErr is not None:
                MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_d0err' + str(file_suffix) + '.dat'), singleimg_MetaData).WriteData(res_d0_err)
                MI.MIfile(os.path.join(self.outFolder, '_rateMap_refMC_baseerr' + str(file_suffix) + '.dat'), singleimg_MetaData).WriteData(res_base_err)
        
        return res_vavg

    def CalcDisplacements(self, nan_interp='xy'):
        """Integrate velocities to compute total displacements since the beginning of the experiment
        
        Parameters
        ----------
        nan_interp : 'z'|'xy'|'xyz'
                     remove NaNs by replacing them with the nearest valid value
                     'z': search for valid value along the z axis (same pixel, nearby times)
                     'xy': search for valid value in the xy plane (same time, nearby pixels)
                     'xyz': search for valid value in 3D (not recommended)
        """

        # Read full velocity map to memory
        vmap_mifile = self.GetMIfile()
        vmap_data = vmap_mifile.Read()
        if (nan_interp=='xyz'):
            vmap_data = NearestReplace(vmap_data)
        elif (nan_interp=='z'):
            for row in range(vmap_data.shape[1]):
                for col in range(vmap_data.shape[2]):
                    cur_mask = np.isnan(vmap_data[:,row,col])
                    vmap_data[:,row,col][cur_mask] = np.interp(np.flatnonzero(cur_mask), np.flatnonzero(~cur_mask), vmap_data[:,row,col][~cur_mask])
        
        displmap_data = np.empty_like(vmap_data)
        dt = 1.0/vmap_mifile.GetFPS()
        displmap_data[0] = np.multiply(vmap_data[0], dt)
        for tidx in range(1, displmap_data.shape[0]):
            if (nan_interp=='xy'):
                vmap_data[tidx] = NearestReplace(vmap_data[tidx])
            displmap_data[tidx] = np.add(displmap_data[tidx-1], np.multiply(vmap_data[tidx], dt))

        MI.MIfile(os.path.join(self.outFolder, '_displMap.dat'), vmap_mifile.GetMetadata()).WriteData(displmap_data)
        cf.ExportDict(vmap_mifile.GetMetadata(), os.path.join(self.outFolder, '_displMap_metadata.ini'), section_name='MIfile')
        
        return displmap_data


    def CalcGradients(self, axis=None):
        """Compute spatial gradients of displacements and velocities, if present
        
        Parameters
        ----------
        axis: None, int or tuple of ints. Gradient is calculated only along the given axis or axes 
              The default (axis = None) is to calculate the gradient for all the axes of the input array. 
              axis may be negative, in which case it counts from the last to the first axis.
        """

        map_prefix = ['_rateMap', '_displMap']
        if axis is None:
            axis = (0, 1, 2)
        elif type(axis) is int:
            axis = (axis)

        for cur_prefix in map_prefix:
            
            # Read full velocity|displacement map to memory
            cur_mifile = self.GetMIfile(name_prefix=cur_prefix, raise_exception=False)
            
            if cur_mifile is not None:
                
                map_data = cur_mifile.Read()
                
                map_gradients = np.gradient(map_data, cur_mifile.GetPixelSize(), axis=axis)
                if (len(axis)==1):
                    map_gradients = [map_gradients]
                
                for axidx in range(len(axis)):
                    out_prefix = cur_prefix + '_grad' + str(axis[axidx])
                    MI.MIfile(os.path.join(self.outFolder, out_prefix+'.dat'), cur_mifile.GetMetadata()).WriteData(map_gradients[axidx])
            


















    def Compute_OLD(self, tRange=None, file_suffix='', silent=True, return_err=False):
        """Computes velocity maps
        
        Parameters
        ----------
        tRange : time range. If None, self.tRange will be used. Use None for single process computation
                Set it to subset of total images for multiprocess computation
        file_suffix : suffix to be appended to filename to differentiate output from multiple processes
        silent : bool. If set to False, procedure will print to output every time steps it goes through. 
                otherwise, it will run silently
        return_err : bool. if True, return mean squred error on the fit
                
        Returns
        -------
        res_3D : 3D velocity map
        """
        
        raise ValueError('THIS FUNCTION HAS KNOWN BUGS TO BE FIXED ACCORDING TO ProcessSinglePixel')

        if not silent:
            start_time = time.time()
            print('Computing velocity maps:')
            cur_progperc = 0
            prog_update = 10
        
        if not self._loaded_metadata:
            self._load_metadata_from_corr()
        
        _MapShape = self.MapShape
        if (tRange is None):
            tRange = self.tRange
        else:
            tRange = self.cmap_mifiles[1].Validate_zRange(tRange)
            if (self.mapMetaData.HasOption('MIfile', 'fps')):
                self.mapMetaData.Set('MIfile', 'fps', str(self.GetFPS() * 1.0/self.tRange[2]))
        if (tRange is None):
            corrFrameIdx_list = list(range(self.MapShape[0]))
        else:
            corrFrameIdx_list = list(range(*tRange))
        _MapShape[0] = len(corrFrameIdx_list)
        
        self.ExportConfig(os.path.join(self.outFolder, 'RateMapsConfig' + str(file_suffix) + '.ini'))

        # Prepare memory
        qdr_g = g2m1_sample(zProfile=self.zProfile)
        vmap = np.zeros(_MapShape)
        write_vmap = MI.MIfile(os.path.join(self.outFolder, '_rateMap' + str(file_suffix) + '.dat'), self.GetMetadata())
        if return_err:
            verr = np.zeros(_MapShape)
            write_verr = MI.MIfile(os.path.join(self.outFolder, '_vErr' + str(file_suffix) + '.dat'), self.GetMetadata())
            
        for tidx in range(_MapShape[0]):
            
            #corrframe_idx = corrFrameIdx_list[tidx]
            
            # find compatible lag indexes
            lag_idxs = []  # index of lag in all_lagtimes list
            t1_idxs = []   # tidx if tidx is t1, tidx-lag if tidx is t2
            sign_list = [] # +1 if tidx is t1, -1 if tidx is t2
            # From largest to smallest, 0 excluded
            for lidx in range(len(self.lagTimes)-1, 0, -1):
                if (self.lagTimes[lidx] <= corrFrameIdx_list[tidx]):
                    bln_add = True
                    if (self.lagRange is not None):
                        bln_add = (-1.0*self.lagTimes[lidx] >= self.lagRange[0])
                    if bln_add:
                        t1_idxs.append(corrFrameIdx_list[tidx]-self.lagTimes[lidx])
                        lag_idxs.append(lidx)
                        sign_list.append(-1)
            # From smallest to largest, 0 included
            for lidx in range(len(self.lagTimes)):
                bln_add = True
                if (self.lagRange is not None):
                    bln_add = (self.lagTimes[lidx] <= self.lagRange[1])
                if bln_add:
                    t1_idxs.append(corrFrameIdx_list[tidx])
                    lag_idxs.append(lidx)
                    sign_list.append(1)
            
            # Populate arrays
            cur_cmaps = np.ones([len(lag_idxs), self.ImageHeight(), self.ImageWidth()])
            cur_lags = np.zeros_like(cur_cmaps)
            cur_signs = np.ones_like(cur_cmaps, dtype=np.int8)
            zero_lidx = -1
            for lidx in range(len(lag_idxs)):
                if (lag_idxs[lidx] > 0):
                    cur_cmaps[lidx] = self.cmap_mifiles[lag_idxs[lidx]].GetImage(t1_idxs[lidx])
                    cur_lags[lidx] = np.ones([self.ImageHeight(), self.ImageWidth()])*self.lagTimes[lag_idxs[lidx]]*1.0/self.GetFPS()
                    cur_signs[lidx] = np.multiply(cur_signs[lidx], sign_list[lidx])
                else:
                    # if lag_idxs[lidx]==0, keep correlations equal to ones and lags equal to zero
                    # just memorize what this index is
                    zero_lidx = lidx
            cur_mask = cur_cmaps > self.conservative_cutoff
            
            
            for ridx in range(self.ImageHeight()):
                for cidx in range(self.ImageWidth()):
                    cur_try_mask = cur_mask[:,ridx,cidx]
                    if (self.maskOpening is not None and np.count_nonzero(cur_try_mask) > 2):
                        for cur_open_range in range(self.maskOpening, 2, -1):
                            # remove thresholding noise by removing N-lag-wide unmasked domains
                            cur_mask_denoise = nd.binary_opening(cur_try_mask, structure=np.ones(cur_open_range))
                            if (np.count_nonzero(cur_try_mask) > 2):
                                cur_use_mask = cur_mask_denoise
                                break
                    if self.consecOnly:
                        cur_use_mask = np.zeros(len(lag_idxs), dtype=bool)
                        cur_hole = 0
                        for ilag_pos in range(zero_lidx+1, len(lag_idxs)):
                            if cur_try_mask[ilag_pos]:
                                cur_use_mask[ilag_pos] = True
                                cur_hole = 0
                            else:
                                cur_hole = cur_hole + 1
                            if (cur_hole > self.maxHoles):
                                break
                        cur_hole = 0
                        for ilag_neg in range(zero_lidx, -1, -1):
                            if cur_try_mask[ilag_neg]:
                                cur_use_mask[ilag_neg] = True
                                cur_hole = 0
                            else:
                                cur_hole = cur_hole + 1
                            if (cur_hole > self.maxHoles):
                                break
                    else:
                        cur_use_mask = cur_try_mask

                    # Only use zero lag correlation when dealing with signed lagtimes
                    cur_use_mask[zero_lidx] = self.signedLags
                        
                    num_nonmasked = np.count_nonzero(cur_use_mask)
                    if (num_nonmasked <= 1):
                        cur_use_mask[zero_lidx] = True
                        # If there are not enough useful correlation values, 
                        # check if the first available lagtimes can be used at least with a generous cutoff
                        # If they are, use them, otherwise just set that cell to nan
                        if (zero_lidx+1 < len(lag_idxs)):
                            if (cur_cmaps[zero_lidx+1,ridx,cidx] > self.generous_cutoff):
                                cur_use_mask[zero_lidx+1] = True
                        if (zero_lidx > 0):
                            if (cur_cmaps[zero_lidx-1,ridx,cidx] > self.generous_cutoff):
                                cur_use_mask[zero_lidx-1] = True
                        num_nonmasked = np.count_nonzero(cur_use_mask)
                        
                    if (num_nonmasked > 1):
                        cur_data = cur_cmaps[:,ridx,cidx][cur_use_mask]
                        if self.signedLags:
                            cur_signs_1d = cur_signs[:,ridx,cidx][cur_use_mask]
                            cur_dt = np.multiply(cur_lags[:,ridx,cidx][cur_use_mask], cur_signs_1d)
                            cur_dr = np.multiply(np.true_divide(invert_monotonic(cur_data, qdr_g), self.qValue), cur_signs_1d)
                            slope, intercept, r_value, p_value, std_err = stats.linregress(cur_dt, cur_dr)
                        else:
                            cur_dt = cur_lags[:,ridx,cidx][cur_use_mask]
                            cur_dr = np.true_divide(invert_monotonic(cur_data, qdr_g), self.qValue)
                            # Here there is the possibility to have only 2 datapoints with the same dt. We need to address that case
                            if (num_nonmasked == 2):
                                if (np.max(cur_dt)==np.min(cur_dt)):
                                    slope = np.mean(cur_dr) * 1.0 / cur_dt[0]
                                    intercept, r_value, p_value, std_err = np.nan, np.nan, np.nan, np.nan
                                else:
                                    slope, intercept, r_value, p_value, std_err = stats.linregress(cur_dt, cur_dr)
                            else:
                                slope, intercept, r_value, p_value, std_err = stats.linregress(cur_dt, cur_dr)
                    else:
                        slope, std_err = np.nan, np.nan
                        
                    vmap[tidx,ridx,cidx] = slope
                    if return_err:
                        verr[tidx,ridx,cidx] = std_err

            write_vmap.WriteData(vmap[tidx], closeAfter=False)
            if return_err:
                write_verr.WriteData(verr[tidx], closeAfter=False)

            if not silent:
                cur_p = (tidx+1)*100/_MapShape[0]
                if (cur_p > cur_progperc+prog_update):
                    cur_progperc = cur_progperc+prog_update
                    print('   {0}% completed...'.format(cur_progperc))
        
        if not silent:
            print('Procedure completed in {0:.1f} seconds!'.format(time.time()-start_time))
            
        if return_err:
            return vmap, verr
        else:
            return vmap
