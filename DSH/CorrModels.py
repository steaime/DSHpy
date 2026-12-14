"""Correlation models: correlations as functions of the decay, their inversion, and fits of decay rates,
for stationary and non-stationary dynamics.

The correlation between two times t and t+tau decays with the "decay" D accumulated between them:

    c(t, t+tau) = baseline + (d0 - baseline) * g(q * D(t, t+tau)),    D(t, t+tau) = integral of Gamma(t') dt' between t and t+tau

where Gamma(t) is the instantaneous decay rate, q the scattering vector and g the shape of the model (class CorrModel),
equal to 1 at D=0 and decaying to 0:
    - 'parabolic', 'affine': directional motion (flow with a parabolic or affine profile along the optical axis).
      Gamma is the velocity and D the displacement: with q set, the functions of this module work with
      displacements and give velocities
    - 'strexp': stretched (beta<1) or compressed (beta>1) exponential relaxation, g = exp(-(q*D)^beta),
      e.g. of soft glassy materials. With q=1, Gamma is the relaxation rate
The parameters of the models are d0 (correlation at zero delay, lower than 1 because of camera noise), baseline
(correlation at long delays, larger than 0 because of stray light) and, for 'strexp', the stretching exponent beta.

Parameters of the models in the fits
------------------------------------
The fitting functions take params = {name: spec}, with name in CorrModel(...).params. spec is either a number
(the parameter is fixed to that value) or a dict with the (optional) keys:
    'value' : value of a fixed parameter, or initial guess of a fitted one (default: PARAM_DEFAULTS)
    'mode' : 'fixed' (default): the parameter is fixed to 'value'
             'free' : fitted at every time (and pixel), together with the rate. Needs fit_corr=True
             'pixel' : one value per pixel (per correlation timetrace), shared by all times
             'global' : one value shared by all pixels and times
    'bounds' : [min, max] of the fitted values (default: PARAM_BOUNDS; None for no bound)
Parameters not given are fixed to their defaults (d0=1, baseline=0, beta=1). Configuration files use the same syntax,
e.g. params = {'beta': {'mode': 'pixel', 'bounds': [0.2, 4]}, 'baseline': 0.02}. See validate_params()

Contents
--------
    - Models: CorrModel, validate_params, g2m1_parab, g2m1_affine, g2m1_strexp, invert_strexp, strexp_mean_time
    - Finite integrals of a rate (forward model): compute_displ_multilag, integral_operator, corr_from_rate
    - Constant rate: fit_rate_displ (linear fit of displacements), fit_rate_corr (nonlinear fit of correlations,
      also of the parameters of the model)
    - Rate varying in time, quasi-stationary (one fit per time): rate_timetrace, signed_timetrace, tune_lag_mask
    - Rate varying in time, all times at once: fit_rate_integrals (linear, on displacements),
      fit_rate_regularized (from correlations, with regularization)

Correlations c(t, t+tau) of a time-resolved measurement are arrays [lag, time] (or [pixel, lag, time]): element [i, j]
correlates times t[j] and t[j+lags[i]], with lags in samples (NaN where j+lags[i] is beyond the last time),
as given by compute_displ_multilag() and CorrMaps.GetCorrTimetrace().
"""
import ast
import functools
import logging

import numpy as np
import scipy.special as ssp
from scipy import optimize
from scipy import sparse
from scipy.sparse import linalg as splinalg
from scipy import ndimage as nd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

CORR_MODELS = ('parabolic', 'affine', 'strexp')
PARAM_DEFAULTS = {'d0': 1.0, 'baseline': 0.0, 'beta': 1.0}
PARAM_BOUNDS = {'d0': (-np.inf, np.inf), 'baseline': (-np.inf, np.inf), 'beta': (0.05, 20.0)}
PARAM_MODES = ('fixed', 'free', 'pixel', 'global')

def _q_displ(displ, q):
    if (np.isscalar(q) and q == 1.0):
        return displ
    else:
        return np.multiply(q, displ)

def _scale_g2m1(g, d0, baseline):
    """Rescales a correlation model g, equal to 1 at zero displacement and decaying to 0,
    so that it goes from d0 (zero displacement) to baseline (large displacements)"""
    return baseline + (d0 - baseline) * g

def _parab_shape(x, derivative=False):
    """g(x) = (pi/4) |erf(sqrt(-i x))|^2 / |x| (and dg/dx if derivative), from the Fresnel integrals"""
    ax = np.abs(x)
    with np.errstate(invalid='ignore', divide='ignore'):
        z = np.sqrt(ax * (2/np.pi))
        S, C = ssp.fresnel(z)
        F = np.square(C) + np.square(S)
        g = np.where(ax == 0, 1.0, (np.pi/2) * F / ax)
        if not derivative:
            return g
        # dF/dx = 2 (C cos(x) + S sin(x)) dz/dx, with dz/dx = 1/(pi z)
        dF = 2 * (C * np.cos(ax) + S * np.sin(ax)) / (np.pi * z)
        dg = (np.pi/2) * (dF * ax - F) / np.square(ax)
    # Series expansion g = 1 - 4x^2/45 + 16x^4/4725 close to 0, where the expression above cancels out
    dg = np.where(ax < 1e-2, ax * (-8/45 + np.square(ax) * (64/4725)), dg)
    return g, np.sign(x) * dg

def _affine_shape(x, derivative=False):
    """g(x) = [sin(x)/x]^2 (and dg/dx if derivative)"""
    # np.sinc(x) = sin(pi*x)/(pi*x), and is 1 for x=0
    sx = np.sinc(np.true_divide(x, np.pi))
    g = np.square(sx)
    if not derivative:
        return g
    with np.errstate(invalid='ignore', divide='ignore'):
        dg = 2 * sx * (x * np.cos(x) - np.sin(x)) / np.square(x)
    # Series expansion g = 1 - x^2/3 + 2x^4/45 close to 0
    dg = np.where(np.abs(x) < 1e-2, x * (-2/3 + np.square(x) * (8/45)), dg)
    return g, dg

def _strexp_shape(x, beta=1.0, derivative=False, beta_derivative=False):
    """g(x) = exp(-|x|^beta) (and dg/dx, dg/dbeta if derivative, beta_derivative)"""
    ax = np.abs(x)
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        p = np.power(ax, beta)
        g = np.exp(-p)
        if not derivative:
            return g
        # Derivatives are set to 0 at x=0 (where dg/dx diverges if beta<1)
        dg = np.where(ax == 0, 0.0, -beta * np.sign(x) * (p / ax) * g)
        dgb = np.where(ax == 0, 0.0, -p * np.log(ax) * g) if beta_derivative else None
    return g, dg, dgb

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
    # Up to version 1.1, with the complex error function:
    #     g = (np.pi/4)*np.true_divide(np.square(np.abs(ssp.erf(np.sqrt(-1j*dotpr)))),np.abs(dotpr))
    # Changed in version 1.2 to the equivalent real form computed by _parab_shape(), ~5 times faster
    # (same values within 2e-13): with z = sqrt(2|q*displ|/pi), erf(sqrt(-i*q*displ)) = (1-i)*(C(z) + i*S(z)),
    # where C and S are the Fresnel integrals (scipy.special.fresnel), so that |erf|^2 = 2*(C^2+S^2).
    # NaN displacements (e.g. image pairs beyond the last image) give NaN, without warnings
    return _scale_g2m1(_parab_shape(np.asarray(dotpr, dtype=float)), d0, baseline)[()]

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
    return _scale_g2m1(_affine_shape(_q_displ(displ, q)), d0, baseline)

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
    Here displ = rate * tau is the dimensionless "decay" accumulated over a delay tau,
    and rate is the relaxation rate (or, for beta=2, the width q*sigma_v of a Gaussian
    distribution of velocities, if q is set). The model is even in displ, and decreases
    monotonically with |displ|
    """
    return _scale_g2m1(_strexp_shape(_q_displ(displ, q), beta), d0, baseline)

def _strexp_max_dr(beta=1.0, min_g2m1=1e-4):
    # q*displ where exp(-(q*displ)^beta) decays to min_g2m1
    return np.power(-np.log(min_g2m1), np.true_divide(1.0, beta))

def invert_strexp(data, d0=1.0, baseline=0.0, beta=1.0):
    """Analytic inversion of g2m1_strexp(): gives q*displ from correlation data

    Parameters
    ----------
    data: array of correlation data (g2-1)
    d0, baseline, beta: parameters of g2m1_strexp() (floats, or arrays broadcastable to data)

    Returns
    -------
    array of q*displ (>=0), same shape as data.
    Correlations above d0 give 0, correlations below baseline (and NaNs) give NaN
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        rel = np.true_divide(np.subtract(data, baseline), np.subtract(d0, baseline))
        res = np.power(-np.log(np.clip(rel, None, 1.0)), np.true_divide(1.0, beta))
        res = np.where(rel > 0, res, np.nan)
    return res[()]

@functools.lru_cache(maxsize=8)
def _inversion_lut(name, max_dr, n_points=20001):
    """Lookup table [s, x] for the inversion of the shape g of a model on [0, max_dr], with s = sqrt(1-g(x)):
    s increases monotonically, and x(s) is linear close to x=0, where g is quadratic"""
    x = np.linspace(0, max_dr, n_points)
    lut = np.stack([np.sqrt(np.clip(1.0 - CorrModel(name).Shape(x), 0, None)), x])
    lut.flags.writeable = False
    return lut

class CorrModel():
    """Model of the correlation between two times, as a function of the decay D accumulated between them:

        c = baseline + (d0 - baseline) * g(q*D)

    Parameters
    ----------
    name : 'parabolic'|'affine'|'strexp' (case insensitive), or another CorrModel (copied)
           'parabolic' : g(x) = (pi/4) |erf(sqrt(-i x))|^2 / |x|. Flow with a parabolic velocity profile
                         along the optical axis: D is the displacement. g decreases monotonically up to
                         x ~ 5.74 (first minimum, where g ~ 0.082)
           'affine' : g(x) = [sin(x)/x]^2. Flow with an affine velocity profile. g decreases monotonically
                      up to x = pi (first zero)
           'strexp' : g(x) = exp(-|x|^beta). Stretched (beta<1) or compressed (beta>1) exponential relaxation:
                      with q=1, D/tau is the relaxation rate (see also strexp_mean_time())

    Attributes
    ----------
    name : name of the model (lowercase)
    params : names of the parameters of the model: ('d0', 'baseline'), plus 'beta' for 'strexp'
             (see the module docstring for their use in the fits)

    The object is called as a function: CorrModel('strexp')(displ, q, d0=0.9, beta=0.7) gives correlations.
    Parameters not given take the values of PARAM_DEFAULTS (d0=1, baseline=0, beta=1).
    Values can be arrays broadcastable to the displacements (e.g. one value per pixel)
    """

    def __init__(self, name='parabolic'):
        if isinstance(name, CorrModel):
            name = name.name
        name = str(name).lower()
        if name not in CORR_MODELS:
            raise ValueError('Unknown correlation model ' + str(name) + '. Available models: ' + ', '.join(CORR_MODELS))
        self.name = name
        self.params = ('d0', 'baseline', 'beta') if name == 'strexp' else ('d0', 'baseline')

    def __repr__(self):
        return '<CorrModel ' + repr(self.name) + '>'

    def __str__(self):
        return self.name

    def __eq__(self, other):
        return isinstance(other, CorrModel) and other.name == self.name

    def __hash__(self):
        return hash(('CorrModel', self.name))

    def GetValues(self, **values):
        """Values of all parameters of the model: those given, and PARAM_DEFAULTS for the others

        Raises ValueError if a parameter does not belong to the model
        """
        unknown = [k for k in values if k not in self.params]
        if len(unknown) > 0:
            raise ValueError('Parameter(s) ' + str(unknown) + ' not defined for model ' + str(self.name) +
                             '. Parameters: ' + ', '.join(self.params))
        res = {k: PARAM_DEFAULTS[k] for k in self.params}
        res.update(values)
        return res

    def Shape(self, x, beta=1.0):
        """Shape g(x) of the model (1 at x=0, decaying to 0), with x = q*D. beta is only used by 'strexp'"""
        x = np.asarray(x, dtype=float)
        if self.name == 'parabolic':
            return _parab_shape(x)
        elif self.name == 'affine':
            return _affine_shape(x)
        else:
            return _strexp_shape(x, beta)

    def ShapeDerivatives(self, x, beta=1.0, beta_derivative=False):
        """Shape g(x) and its derivatives (analytic)

        Returns
        -------
        g : g(x)
        dg : dg/dx
        dgb : dg/dbeta ('strexp' with beta_derivative=True), or None
        """
        x = np.asarray(x, dtype=float)
        if self.name == 'parabolic':
            return _parab_shape(x, derivative=True) + (None,)
        elif self.name == 'affine':
            return _affine_shape(x, derivative=True) + (None,)
        else:
            return _strexp_shape(x, beta, derivative=True, beta_derivative=beta_derivative)

    def __call__(self, displ, q=1.0, **values):
        """Correlations baseline + (d0 - baseline) * g(q*displ) for given displacements (decays)"""
        v = self.GetValues(**values)
        return _scale_g2m1(self.Shape(_q_displ(displ, q), v.get('beta', 1.0)), v['d0'], v['baseline'])

    def MaxDr(self, beta=1.0):
        """q*D until which the model decreases monotonically: truncated before the first minimum for 'parabolic' (4.5)
        and 'affine' (2.55), q*D where g decays to 1e-4 for 'strexp' (it depends on beta)"""
        if self.name == 'parabolic':
            return 4.5
        elif self.name == 'affine':
            return 2.55
        else:
            return _strexp_max_dr(beta)

    def Invert(self, corr, q=1.0, **values):
        """Converts correlations into displacements (decays D, in units of 1/q)

        Parameters
        ----------
        corr : array of correlation data (any shape)
        q : scattering vector
        values : parameters of the model (floats, or arrays broadcastable to corr)

        Returns
        -------
        array of displacements (>=0), same shape as corr. Correlations above d0 give 0.
        'strexp' is inverted analytically (correlations below the baseline give NaN), the other models by
        interpolation of a lookup table, on their monotonic part only (q*D up to MaxDr()):
        correlations below the model at MaxDr() give NaN. NaN correlations give NaN
        """
        v = self.GetValues(**values)
        corr = np.asarray(corr, dtype=float)
        if self.name == 'strexp':
            qd = invert_strexp(corr, v['d0'], v['baseline'], v['beta'])
        else:
            with np.errstate(invalid='ignore', divide='ignore'):
                rel = np.true_divide(corr - v['baseline'], np.subtract(v['d0'], v['baseline']))
                s = np.sqrt(np.clip(1.0 - rel, 0, None))
            lut = _inversion_lut(self.name, self.MaxDr())
            qd = np.where(np.isnan(s), np.nan, np.interp(s, lut[0], lut[1], right=np.nan))
        return np.true_divide(qd, q)[()]

def validate_params(corr_model, params=None):
    """Checks and completes the specifications of the parameters of a correlation model (see the module docstring)

    Parameters
    ----------
    corr_model : CorrModel, or its name
    params : None, or dict {name: spec}, or its string representation (e.g. read from a configuration file).
             spec is a number (fixed value), or a dict with keys 'value', 'mode', 'bounds' (all optional)

    Returns
    -------
    dict {name: {'value': float, 'mode': str, 'bounds': (min, max)}} for every parameter of the model
    """
    model = CorrModel(corr_model)
    if params is None:
        params = {}
    if isinstance(params, str):
        params = ast.literal_eval(params)
    if not isinstance(params, dict):
        raise ValueError('params must be a dict {name: spec} (' + str(params) + ' given)')
    unknown = [k for k in params if k not in model.params]
    if len(unknown) > 0:
        raise ValueError('Parameter(s) ' + str(unknown) + ' not defined for model ' + str(model.name) +
                         '. Parameters: ' + ', '.join(model.params))
    res = {}
    for name in model.params:
        spec = params.get(name, PARAM_DEFAULTS[name])
        if isinstance(spec, str):
            spec = ast.literal_eval(spec)
        if isinstance(spec, dict):
            bad_keys = [k for k in spec if k not in ['value', 'mode', 'bounds']]
            if len(bad_keys) > 0:
                raise ValueError('Unknown key(s) ' + str(bad_keys) + ' in the specifications of parameter ' + name +
                                 ': use value, mode, bounds')
            value = spec.get('value', PARAM_DEFAULTS[name])
            mode = str(spec.get('mode', 'fixed')).lower()
            bounds = spec.get('bounds', PARAM_BOUNDS[name])
        else:
            value, mode, bounds = spec, 'fixed', PARAM_BOUNDS[name]
        value = float(value)
        if mode not in PARAM_MODES:
            raise ValueError('Unknown mode ' + str(mode) + ' for parameter ' + name + '. Available modes: ' + ', '.join(PARAM_MODES))
        if bounds is None:
            bounds = (None, None)
        if len(bounds) != 2:
            raise ValueError('Bounds of parameter ' + name + ' must be [min, max] (' + str(bounds) + ' given)')
        lo = -np.inf if bounds[0] is None else float(bounds[0])
        hi = np.inf if bounds[1] is None else float(bounds[1])
        if not lo < hi:
            raise ValueError('Bounds of parameter ' + name + ' must be [min, max] with min < max (' + str(bounds) + ' given)')
        if (mode != 'fixed' and not lo <= value <= hi):
            raise ValueError('Initial value {0} of parameter {1} out of its bounds {2}'.format(value, name, [lo, hi]))
        if (name == 'beta' and not value > 0):
            raise ValueError('Stretching exponent beta must be positive (' + str(value) + ' given)')
        res[name] = {'value': value, 'mode': mode, 'bounds': (lo, hi)}
    return res

def _names_with_mode(specs, *modes):
    return [name for name, spec in specs.items() if spec['mode'] in modes]

def strexp_mean_time(rate, beta, q=1.0):
    """Mean relaxation time of a stretched exponential decay exp(-(q*rate*tau)^beta) (its integral over tau):

        <tau> = Gamma(1 + 1/beta) / (q*rate)

    which is the relaxation time 1/(q*rate) for beta=1 (rel_time_int of CorrDecay, up to version 1.1).
    rate and beta can be arrays (e.g. rate and beta maps of RateMaps)
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.true_divide(ssp.gamma(1.0 + np.true_divide(1.0, beta)), np.multiply(q, rate))


# --------------------------------------------------------------------------
# Finite integrals of a rate
# --------------------------------------------------------------------------

def _validate_lags(lags):
    """Time delays as a 1D integer array. Raises ValueError if they are not positive integers"""
    lags = np.asarray(lags)
    if lags.ndim != 1:
        raise ValueError('Time delays must be a 1D list of positive integers (' + str(lags) + ' given)')
    if (lags.size > 0 and not (np.all(lags > 0) and np.all(lags == np.round(lags)))):
        raise ValueError('Time delays must be positive integers (' + str(lags) + ' given)')
    return lags.astype(int)

def compute_displ_multilag(v, lagtimes, dt=1.0):
    """Compute discrete displacements from a velocity array and a list of lagtimes
        (more generally: the integrals of a rate between t and t+tau)

    Parameters
    ----------
    v: array of instantaneous velocities (n timepoints, spaced by dt)
    lagtimes: (int) list of (positive) time delays, in units of dt (m delays). ValueError if a delay is not
              a positive integer
    dt: time lag between points

    Returns
    -------
    dx: m x n matrix of finite displacements
    element [i,j] will be integral of v between j and j+lagtimes[i]:
    dt * (v[j+1] + ... + v[j+lagtimes[i]]), i.e. v[k] is the average velocity between k-1 and k
    (v[0] does not enter any integral).
    if j+lagtimes[i]>=len(v), it will be np.nan. Non-finite velocities (e.g. NaN) only make NaN
    the integrals that include them
    """
    v = np.asarray(v, dtype=float)
    lagtimes = _validate_lags(lagtimes)
    res = np.full((len(lagtimes), len(v)), np.nan)
    # Cumulative sums of the finite velocities and number of non-finite ones: differences of the sums
    # between j and j+lag only involve v[j+1], ..., v[j+lag]
    finite = np.isfinite(v)
    csums = np.cumsum(np.where(finite, v, 0.0))
    nbad = np.cumsum(~finite)
    for i, lag in enumerate(lagtimes):
        if lag >= len(v):
            continue
        cur = dt*np.subtract(csums[lag:], csums[:-lag])
        res[i,:-lag] = np.where(nbad[lag:] - nbad[:-lag] > 0, np.nan, cur)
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

def _fixed_values(model, params):
    """Values of the parameters of a model, for functions that do not fit them (all modes must be 'fixed')"""
    specs = validate_params(model, params)
    not_fixed = _names_with_mode(specs, 'free', 'pixel', 'global')
    if len(not_fixed) > 0:
        raise ValueError('Parameter(s) ' + str(not_fixed) + ' cannot be fitted here: only fixed values can be used')
    return {name: spec['value'] for name, spec in specs.items()}

def corr_from_rate(rate, lags, dt=1.0, times=None, corr_model='parabolic', q=1.0, params=None):
    """Correlations c(t, t+tau) [lag, time] predicted from a rate as a function of time (forward model)

    c(t_j, t_j+tau_i) = baseline + (d0-baseline) * g(q * D[i, j]), with D[i, j] the integral of the rate
    between t_j and t_{j+lags[i]}: rate[k] is the average rate between times k-1 and k (as in compute_displ_multilag())

    Parameters
    ----------
    rate : 1D array, rate at every time (NaNs only propagate to the integrals that include them;
           rate[0] does not enter any integral)
    lags : time delays, in samples (positive integers: ValueError otherwise)
    dt : time between samples (used if times is None)
    times : None, or 1D array with the time of every sample, for non-uniform sampling
    corr_model : CorrModel, or its name
    q : scattering vector (the rate is in units of 1/q per unit time)
    params : values of the parameters of the model: dict {name: value} (see validate_params(); only fixed values)

    Returns
    -------
    corr : 2D array [lag, time], NaN where t_j+tau_i is beyond the last time
    """
    model = CorrModel(corr_model)
    values = _fixed_values(model, params)
    rate = np.asarray(rate, dtype=float)
    if times is None:
        displ = compute_displ_multilag(rate, lags, dt)
    else:
        times = np.asarray(times, dtype=float)
        if times.shape != rate.shape:
            raise ValueError('times must have one element per time ({0} given, {1} needed)'.format(times.shape, rate.shape))
        # rate[k] * (t[k] - t[k-1]): rate[0] does not enter
        displ = compute_displ_multilag(np.concatenate([[0.0], rate[1:] * np.diff(times)]), lags, 1.0)
    return model(displ, q, **values)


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
        with np.errstate(invalid='ignore'):
            if yrange[0] is not None:
                res &= values >= yrange[0]
            if yrange[1] is not None:
                res &= values <= yrange[1]
    return res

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

def _validate_process_options(method, fit_corr, fit_yrange, specs=None):
    """Checks options of rate_timetrace() (and RateMaps): returns method (lowercase) and fit_yrange (validated)
    specs (from validate_params()): parameters with mode 'free' need fit_corr=True"""
    method = _validate_method(method)
    if (fit_corr and method == 'mean'):
        raise ValueError('method="mean" (average of point-wise slopes of displacements) cannot be used with fit_corr=True')
    if (specs is not None and not fit_corr):
        free = _names_with_mode(specs, 'free')
        if len(free) > 0:
            raise ValueError('Parameter(s) ' + str(free) + ' with mode "free" can only be fitted with fit_corr=True')
    return method, _validate_yrange(fit_yrange)

def _all_equal(dt, rtol=1e-9):
    """True if all time delays are equal (within rtol, for non-uniform sampling), or if there are none"""
    dt = np.asarray(dt, dtype=float)
    if len(dt) == 0:
        return True
    return np.max(dt) - np.min(dt) <= rtol * np.max(np.abs(dt))

def _linear_fits(x, y, w, method, offset=0.0, axis=-1, artificial=None):
    """Linear fits y = rate * x + offset of many curves at once (closed-form least squares along `axis`)

    Parameters
    ----------
    x, y : arrays, broadcastable together
    w : boolean array (broadcastable), data to fit. Non-finite x or y are not fitted
    method : see fit_rate_displ()
    offset : offset used by 'linfit' and 'lstsq_wint' for curves whose x are all equal (within a relative tolerance
             of 1e-9): float, or array broadcastable to the results
    artificial : None, or boolean array (broadcastable): data that are fitted, but are not measurements (the
             correlation at zero delay of rate_timetrace()). They are not counted in the degrees of freedom
             of the error estimates

    Returns
    -------
    dict with arrays (shape of the inputs without axis): 'rate', 'offset', 'rate_err', 'offset_err', 'rss', 'n'
    (number of data fitted), 'fallback' (True for curves fitted with the given offset).
    rate, offset, rss and errors are NaN for curves without data at x != 0 (also for empty curves)
    """
    x, y, w = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(w, dtype=bool))
    w = w & np.isfinite(x) & np.isfinite(y)
    x0 = np.where(w, x, 0.0)
    y0 = np.where(w, y, 0.0)
    nz = w & (x0 != 0)
    n = np.count_nonzero(w, axis=axis)
    n_nz = np.count_nonzero(nz, axis=axis)
    # Number of measurements, for the degrees of freedom of the errors
    n_dof = n if artificial is None else n - np.count_nonzero(w & np.asarray(artificial, dtype=bool), axis=axis)
    nodata = (n_nz == 0)
    _e = lambda a: np.expand_dims(a, axis)
    with np.errstate(invalid='ignore', divide='ignore'):
        fallback = np.zeros(n.shape, dtype=bool)
        offset_err = np.full(n.shape, np.nan)
        if method == 'lstsq':
            sxx = np.sum(x0 * x0, axis=axis)
            rate = np.sum(x0 * y0, axis=axis) / sxx
            fit_off = np.zeros(n.shape)
            resid = np.where(w, y0 - _e(rate) * x0, 0.0)
            rss = np.sum(resid * resid, axis=axis)
            rate_err = np.where(n_dof > 1, np.sqrt(rss / ((n_dof - 1) * sxx)), np.nan)
        elif method == 'mean':
            slopes = np.where(nz, y0 / np.where(nz, x0, 1.0), 0.0)
            rate = np.sum(slopes, axis=axis) / n_nz
            dev = np.where(nz, slopes - _e(rate), 0.0)
            # Standard error on the mean of point-wise slopes
            rate_err = np.where(n_nz > 1, np.sqrt(np.sum(dev * dev, axis=axis) / ((n_nz - 1) * n_nz)), np.nan)
            fit_off = np.zeros(n.shape)
            resid = np.where(w, y0 - _e(rate) * x0, 0.0)
            rss = np.sum(resid * resid, axis=axis)
        else:
            xm = np.sum(x0, axis=axis) / n
            ym = np.sum(y0, axis=axis) / n
            dx = np.where(w, x0 - _e(xm), 0.0)
            sxx = np.sum(dx * dx, axis=axis)
            rate = np.sum(dx * np.where(w, y0 - _e(ym), 0.0), axis=axis) / sxx
            fit_off = ym - rate * xm
            # initial: no error for empty curves (they have no data at x != 0: their results are NaN)
            xmax = np.max(np.where(w, x0, -np.inf), axis=axis, initial=-np.inf)
            xmin = np.min(np.where(w, x0, np.inf), axis=axis, initial=np.inf)
            fallback = ((xmax - xmin) <= 1e-9 * np.maximum(np.abs(xmax), np.abs(xmin))) & ~nodata
            if np.any(fallback):
                # The offset cannot be fitted: use the one given
                off_fb = np.broadcast_to(offset, n.shape)
                rate = np.where(fallback, (ym - off_fb) / xm, rate)
                fit_off = np.where(fallback, off_fb, fit_off)
            resid = np.where(w, y0 - _e(rate) * x0 - _e(fit_off), 0.0)
            rss = np.sum(resid * resid, axis=axis)
            s2 = np.where((n_dof > 2) & ~fallback, rss / (n_dof - 2), np.nan)
            rate_err = np.sqrt(s2 / sxx)
            offset_err = np.sqrt(s2 * (1.0 / n + xm * xm / sxx))
    res = {'rate': rate, 'offset': np.asarray(fit_off, dtype=float), 'rate_err': rate_err, 'offset_err': offset_err,
           'rss': rss, 'n': n, 'fallback': fallback}
    for key in ['rate', 'offset', 'rate_err', 'offset_err', 'rss']:
        res[key] = np.where(nodata, np.nan, res[key])
    return res

def fit_rate_displ(dt, dr, method='linfit', offset=0.0):
    """Rate from displacements measured at different time delays: linear fit dr = rate * dt + offset

    Parameters
    ----------
    dt : 1D array of time delays (signed, if displacements are signed)
    dr : 1D array of displacements (e.g. from CorrModel.Invert()), same length as dt. NaNs are ignored
    method : 'linfit'|'lstsq'|'lstsq_wint'|'mean'
             'linfit', 'lstsq_wint' : least squares with intercept (since version 1.2, the two names
                        give the same fit, also in rate_timetrace())
             'lstsq' : least squares with zero intercept
             'mean' : average of the point-wise slopes dr/dt (zero delays excluded)
    offset : intercept used by 'linfit' and 'lstsq_wint' when all delays are equal, within a relative tolerance
             of 1e-9 (the intercept cannot be fitted then)

    Returns
    -------
    dict with
        'rate' : slope (NaN if there are no data at nonzero delay)
        'offset' : intercept (0 for 'lstsq' and 'mean')
        'rate_err' : standard error on the rate (for 'mean': standard error on the mean of the point-wise slopes).
                     NaN if there are not more data than fitted parameters, or if all delays are equal
        'offset_err' : standard error on the offset ('linfit', 'lstsq_wint'), NaN otherwise
        'rss' : sum of squared residuals
        'n' : number of data fitted
    """
    method = _validate_method(method)
    dt = np.asarray(dt, dtype=float)
    dr = np.asarray(dr, dtype=float)
    if dt.shape != dr.shape or dt.ndim != 1:
        raise ValueError('dt and dr must be 1D arrays of the same length ({0}, {1} given)'.format(dt.shape, dr.shape))
    res = _linear_fits(dt, dr, True, method, offset=offset, axis=-1)
    out = {key: float(res[key]) for key in ['rate', 'offset', 'rate_err', 'offset_err', 'rss']}
    out['n'] = int(res['n'])
    return out


# --------------------------------------------------------------------------
# Nonlinear fits of correlations (batched Levenberg-Marquardt)
# --------------------------------------------------------------------------

# Data points per chunk of problems fitted at once by _lm_fit()
_LM_CHUNK_POINTS = 2**21
# Floor of the Marquardt damping, relative to the squared norm of the column of the Jacobian with a unit derivative
# of the shape of the model (see _LMProblem.DampFloors())
_LM_DAMP_FLOOR = 0.1

def _diag_floor(A):
    """Diagonal of square matrices [..., k, k], floored to be positive (for the Marquardt damping)"""
    d = np.diagonal(A, axis1=-2, axis2=-1).copy()
    if d.shape[-1] > 0:
        d = np.maximum(d, 1e-12 * np.max(d, axis=-1, keepdims=True))
    return np.where(d > 0, d, 1.0)

def _damp(A, lam, floor=None):
    """A + lam * diag(A) (Marquardt damping), lam [N] broadcast on the leading axes of the matrices A [N, ..., k, k]

    floor : None, or array [N, ..., k] (diagonal of A): lower limit of the diagonal multiplied by lam
    """
    if A.shape[-1] == 0:
        return A
    d = _diag_floor(A)
    if floor is not None:
        d = np.maximum(d, floor)
    lam = np.reshape(lam, lam.shape + (1,) * (A.ndim - 2 - lam.ndim))
    return A + (lam[..., None] * d)[..., None] * np.eye(A.shape[-1])

def _solve(A, b):
    """np.linalg.solve for stacks of matrices A [..., k, k] and right-hand sides b [..., k, j], also with k=0 or j=0"""
    if A.shape[-1] == 0 or b.shape[-1] == 0:
        # np.broadcast() of empty arrays: np.broadcast_shapes() needs numpy >= 1.20
        lead = np.broadcast(np.empty(A.shape[:-2], dtype=bool), np.empty(b.shape[:-2], dtype=bool)).shape
        return np.zeros(lead + b.shape[-2:])
    return np.linalg.solve(A, b)

def _pinv(A):
    if A.shape[-1] == 0:
        return A.copy()
    return np.linalg.pinv(A)

def _normal_blocks(r, Jl, Jp, Jg):
    """Blocks of the normal equations of N problems [N, G, M, K] (see _lm_step())"""
    blocks = {'A': np.einsum('ngmki,ngmkj->ngmij', Jl, Jl), 'B': np.einsum('ngmki,ngmkj->ngmij', Jl, Jp),
              'E': np.einsum('ngmki,ngmkj->ngmij', Jl, Jg), 'C': np.einsum('ngmki,ngmkj->ngij', Jp, Jp),
              'F': np.einsum('ngmki,ngmkj->ngij', Jp, Jg), 'G': np.einsum('ngmki,ngmkj->nij', Jg, Jg)}
    if r is not None:
        blocks.update({'gl': np.einsum('ngmki,ngmk->ngmi', Jl, r), 'gp': np.einsum('ngmki,ngmk->ngi', Jp, r),
                       'gg': np.einsum('ngmki,ngmk->ni', Jg, r)})
    return blocks

def _eliminate_local(b, Ainv_B, Ainv_E):
    """Schur complements of the local blocks: matrices of group and problem parameters"""
    Spp = b['C'] - np.einsum('ngmik,ngmil->ngkl', b['B'], Ainv_B)
    Spg = b['F'] - np.einsum('ngmik,ngmil->ngkl', b['B'], Ainv_E)
    Sgg = b['G'] - np.einsum('ngmik,ngmil->nkl', b['E'], Ainv_E)
    return Spp, Spg, Sgg

def _lm_step(r, Jl, Jp, Jg, lam, floors=None):
    """Levenberg-Marquardt step of N independent problems, each made of G groups of M curves of K points,
    with kl local parameters per curve, kp parameters per group and kg parameters per problem.

    The normal equations are solved eliminating first the local parameters (block diagonal), then the group
    parameters (block diagonal too): Schur complements, with matrices of size kl, kp and kg only.

    r : residuals [N, G, M, K]; Jl, Jp, Jg : Jacobians [N, G, M, K, k] of local, group and problem parameters;
    lam : damping [N]
    floors : None, or lower limits of the damped diagonal of local [N, G, M, kl], group [N, G, kp] and problem [N, kg]
             parameters (see _LMProblem.DampFloors())
    Returns the steps of local [N, G, M, kl], group [N, G, kp] and problem [N, kg] parameters
    """
    floors = [None] * 3 if floors is None else floors
    b = _normal_blocks(r, Jl, Jp, Jg)
    Ad = _damp(b['A'], lam, floors[0])
    b['C'] = _damp(b['C'], lam, floors[1])
    b['G'] = _damp(b['G'], lam, floors[2])
    Xb = _solve(Ad, b['B'])
    Xe = _solve(Ad, b['E'])
    u = _solve(Ad, b['gl'][..., None])[..., 0]
    Spp, Spg, Sgg = _eliminate_local(b, Xb, Xe)
    rp = np.einsum('ngmik,ngmi->ngk', b['B'], u) - b['gp']
    rg = np.einsum('ngmik,ngmi->nk', b['E'], u) - b['gg']
    Yg = _solve(Spp, Spg)
    v = _solve(Spp, rp[..., None])[..., 0]
    T = Sgg - np.einsum('ngik,ngil->nkl', Spg, Yg)
    dg = _solve(T, (rg - np.einsum('ngik,ngi->nk', Spg, v))[..., None])[..., 0]
    dp = v - np.einsum('ngik,nk->ngi', Yg, dg)
    dl = -u - np.einsum('ngmik,ngk->ngmi', Xb, dp) - np.einsum('ngmik,nk->ngmi', Xe, dg)
    return dl, dp, dg

def _lm_covariances(Jl, Jp, Jg):
    """Unscaled covariance matrices (pseudo-inverses of the normal matrices, at the solution).
    Returns covariances of local [N, G, M, kl, kl] (NaN if there are group or problem parameters),
    group [N, G, kp, kp] and problem [N, kg, kg] parameters"""
    b = _normal_blocks(None, Jl, Jp, Jg)
    Ainv = _pinv(b['A'])
    if Jp.shape[-1] == 0 and Jg.shape[-1] == 0:
        return Ainv, b['C'], b['G']
    Spp, Spg, Sgg = _eliminate_local(b, np.einsum('ngmij,ngmjk->ngmik', Ainv, b['B']), np.einsum('ngmij,ngmjk->ngmik', Ainv, b['E']))
    Sinv = _pinv(Spp)
    Yg = np.einsum('ngij,ngjk->ngik', Sinv, Spg)
    cov_g = _pinv(Sgg - np.einsum('ngik,ngil->nkl', Spg, Yg))
    cov_p = Sinv + np.einsum('ngik,nkl,ngjl->ngij', Yg, cov_g, Yg)
    return np.full(b['A'].shape, np.nan), cov_p, cov_g

class _LMProblem():
    """Correlations c = baseline + (d0-baseline) * g(q*(rate*x + offset)) of N independent problems,
    each made of G groups of M curves of K points, for _lm_fit()"""

    def __init__(self, y, w, x, q, model, local, group, glob):
        self.y, self.w, self.x = y, w, np.where(w, x, 0.0)
        self.q, self.model = q, model
        self.local, self.group, self.glob = list(local), list(group), list(glob)
        self.fitted = self.local + self.group + self.glob
        self.names = ['rate', 'offset'] + list(model.params)

    def _Expand(self, v):
        """Parameter values v (dict of arrays [n, G, M], [n, G] or [n]) broadcastable to the data [n, G, M, K]"""
        e = {}
        for name in self.names:
            val = v[name]
            if name in self.glob:
                e[name] = val[:, None, None, None]
            elif name in self.group:
                e[name] = val[:, :, None, None]
            else:
                e[name] = val[..., None]
        return e

    def DampFloors(self, idx, v):
        """Lower limits of the Marquardt damping (see _lm_step()) of local [n, G, M, kl], group [n, G, kp] and problem [n, kg]
        parameters, for problems idx with parameter values v: _LM_DAMP_FLOOR times the squared norms of the columns
        of the Jacobian with a unit derivative of the shape g of the model, and g=0 (for d0 and baseline; 0 for beta).

        Absolute floor, as the scaling of MINPACK: close to rate*x+offset=0, the models are flat and the Jacobian
        of rate and offset almost vanishes. Damped with that Jacobian only, their steps would be huge and fail
        (e.g. curves at rest), and joint fits of many curves, with one damping, could not converge.
        Only used for joint fits (problems with group or problem parameters): the damping of single curves adapts
        to each curve, and the floors would slow down their convergence to minima where the model is flat
        """
        w, x = self.w[idx], self.x[idx]
        e = self._Expand(v)
        amp2 = np.square((e['d0'] - e['baseline']) * self.q)
        scale = {'rate': amp2 * np.square(x), 'offset': amp2, 'd0': 1.0, 'baseline': 1.0}
        cols = [np.where(w, scale.get(name, 0.0), 0.0) for name in self.fitted]
        if len(cols) == 0:
            norms = np.zeros(w.shape[:3] + (0,))
        else:
            norms = _LM_DAMP_FLOOR * np.sum(np.stack(cols, axis=-1), axis=3)
        kl, kp = len(self.local), len(self.group)
        return norms[..., :kl], np.sum(norms[..., kl:kl+kp], axis=2), np.sum(norms[..., kl+kp:], axis=(1, 2))

    def Evaluate(self, idx, v, jac=False):
        """Residuals [n, G, M, K] (0 for data not fitted) and, if jac, Jacobians of local, group and problem parameters,
        for problems idx, with parameter values v (dict of arrays [n, G, M], [n, G] or [n])"""
        y, w, x = self.y[idx], self.w[idx], self.x[idx]
        e = self._Expand(v)
        qD = self.q * (e['rate'] * x + e['offset'])
        beta = e['beta'] if 'beta' in e else 1.0
        amp = e['d0'] - e['baseline']
        with np.errstate(invalid='ignore', over='ignore'):
            if np.count_nonzero(w) < 0.8 * w.size:
                # Evaluate the model on the data to fit only (the shape of 'parabolic' is the most expensive part)
                betaw = np.broadcast_to(beta, qD.shape)[w] if np.ndim(beta) > 0 else beta
                shape = self.model.ShapeDerivatives(qD[w], betaw, beta_derivative=('beta' in self.fitted)) if jac \
                        else (self.model.Shape(qD[w], betaw),)
                full = []
                for cur in shape:
                    if cur is None:
                        full.append(None)
                    else:
                        arr = np.zeros(qD.shape)
                        arr[w] = cur
                        full.append(arr)
                g, dg, dgb = (full + [None, None])[:3]
            elif jac:
                g, dg, dgb = self.model.ShapeDerivatives(qD, beta, beta_derivative=('beta' in self.fitted))
            else:
                g = self.model.Shape(qD, beta)
            r = np.where(w, e['baseline'] + amp * g - y, 0.0)
            if not jac:
                return r
            cols = []
            for name in self.fitted:
                if name == 'rate':
                    col = amp * dg * (self.q * x)
                elif name == 'offset':
                    col = amp * dg * self.q
                elif name == 'd0':
                    col = g
                elif name == 'baseline':
                    col = 1.0 - g
                else:
                    col = amp * dgb
                cols.append(np.where(w, col, 0.0))
        J = np.stack(cols, axis=-1) if len(cols) > 0 else np.zeros(r.shape + (0,))
        kl, kp = len(self.local), len(self.group)
        return r, J[..., :kl], J[..., kl:kl+kp], J[..., kl+kp:]

def _pinned_columns(pinned, J):
    """pinned [n, G, M, k], [n, G, k] or [n, k] (parameters kept fixed) reshaped to broadcast to the Jacobian J [n, G, M, K, k]"""
    return np.reshape(pinned, pinned.shape[:-1] + (1,) * (J.ndim - pinned.ndim) + pinned.shape[-1:])

def _bounded_step(r, jacs, lam, floors, kinds, v, lo, hi, bounded):
    """Levenberg-Marquardt step with bounds (active set): parameters at a bound whose step and gradient both point
    outwards are kept fixed (their columns of the Jacobian are set to 0) and the step of the other parameters is computed
    again, until no other parameter at a bound points outwards (or after len(bounded)+2 passes: remaining steps
    pointing outwards are clipped by the caller).
    With the gradient condition, the parameters kept at their bounds when the steps of the others vanish satisfy the
    Karush-Kuhn-Tucker conditions

    Parameters
    ----------
    r, jacs, lam, floors : residuals, Jacobians [Jl, Jp, Jg], damping and its floors, see _lm_step()
    kinds : lists of names of the local, group and problem parameters
    v : dict {name: array}, current values
    lo, hi : dicts {name: float}, bounds
    bounded : names of the fitted parameters with at least one finite bound

    Returns
    -------
    steps of local [n, G, M, kl], group [n, G, kp] and problem [n, kg] parameters (0 for the parameters kept fixed)
    """
    steps = _lm_step(r, *jacs, lam, floors)
    if len(bounded) == 0:
        return steps
    # Gradients of the cost (halved), local [n, G, M, kl], group [n, G, kp] and problem [n, kg]
    grads = [np.einsum('ngmki,ngmk->ngmi', jacs[0], r), np.einsum('ngmki,ngmk->ngi', jacs[1], r),
             np.einsum('ngmki,ngmk->ni', jacs[2], r)]
    pinned = [np.zeros(step.shape, dtype=bool) for step in steps]
    for _ in range(len(bounded) + 2):
        new = False
        for k, names in enumerate(kinds):
            for j, name in enumerate(names):
                if name not in bounded:
                    continue
                step, grad = steps[k][..., j], grads[k][..., j]
                out = ((v[name] <= lo[name]) & (step < 0) & (grad >= 0)) | ((v[name] >= hi[name]) & (step > 0) & (grad <= 0))
                out &= ~pinned[k][..., j]
                if np.any(out):
                    pinned[k][..., j] |= out
                    new = True
        if not new:
            break
        steps = _lm_step(r, *[np.where(_pinned_columns(p, J), 0.0, J) for p, J in zip(pinned, jacs)], lam, floors)
    return [np.where(p, 0.0, step) for p, step in zip(pinned, steps)]

def _lm_core(prob, vals, bounds, max_iter, ftol, xtol):
    """Batched Levenberg-Marquardt minimization for _lm_fit() (vals is updated in place). Returns converged [N]

    Bounds are handled with an active set (see _bounded_step()): convergence is tested on the steps of the parameters
    that are not kept at their bounds. Problems that reach max_iter iterations, or whose damping exceeds 1e12 (no step
    decreases the cost), are not converged: e.g. some fits whose minimum is where the model is flat (rate*x+offset=0
    at some delays, for the 'parabolic' and 'affine' models), where the linearized models miss the curvature of the cost
    """
    N = prob.y.shape[0]
    r = prob.Evaluate(np.arange(N), vals)
    cost = np.sum(r * r, axis=(1, 2, 3))
    lam = np.full(N, 1e-3)
    active = np.isfinite(cost) & (np.count_nonzero(prob.w, axis=(1, 2, 3)) > 0)
    converged = ~active
    lo = {name: bounds.get(name, (-np.inf, np.inf))[0] for name in prob.fitted}
    hi = {name: bounds.get(name, (-np.inf, np.inf))[1] for name in prob.fitted}
    bounded = [name for name in prob.fitted if (np.isfinite(lo[name]) or np.isfinite(hi[name]))]
    kinds = [prob.local, prob.group, prob.glob]
    # Floors of the damping for joint fits of many curves only (see _LMProblem.DampFloors())
    joint = len(prob.group) + len(prob.glob) > 0
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        v = {name: vals[name][idx] for name in prob.names}
        r, Jl, Jp, Jg = prob.Evaluate(idx, v, jac=True)
        floors = prob.DampFloors(idx, v) if joint else None
        steps = _bounded_step(r, [Jl, Jp, Jg], lam[idx], floors, kinds, v, lo, hi, bounded)
        trial = dict(v)
        for names, step in zip(kinds, steps):
            for j, name in enumerate(names):
                trial[name] = np.clip(v[name] + step[..., j], lo[name], hi[name])
        r_new = prob.Evaluate(idx, trial)
        cost_new = np.sum(r_new * r_new, axis=(1, 2, 3))
        cur_cost = cost[idx]
        better = cost_new < cur_cost
        small = np.ones(idx.size, dtype=bool)
        for name in prob.fitted:
            step = np.abs(trial[name] - v[name]).reshape(idx.size, -1)
            small &= np.all(step <= xtol * (np.abs(v[name]).reshape(idx.size, -1) + xtol), axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            rel_decrease = (cur_cost - cost_new) / np.where(cur_cost > 0, cur_cost, 1.0)
        acc = idx[better]
        for name in prob.fitted:
            vals[name][acc] = trial[name][better]
        cost[acc] = cost_new[better]
        lam[idx] = np.where(better, np.maximum(lam[idx] * 0.1, 1e-12), lam[idx] * 10)
        stuck = lam[idx] > 1e12
        done = small | (better & (rel_decrease <= ftol)) | stuck | (cost[idx] <= 0)
        active[idx[done]] = False
        converged[idx[done & ~stuck]] = True
    return converged

def _lm_fit(y, w, x, q, model, values, local, group=(), glob=(), bounds=None, max_iter=200, ftol=1e-12, xtol=1e-10):
    """Batched Levenberg-Marquardt least-squares fit of correlations c = baseline + (d0-baseline) * g(q*(rate*x + offset))

    Parameters
    ----------
    y, w, x : arrays [N, G, M, K]: N independent problems, each made of G groups of M curves of K points:
              correlations, data to fit (boolean) and time delays
    q : scattering vector
    model : CorrModel
    values : dict {name: array} with the values of 'rate', 'offset' and of the parameters of the model,
             broadcastable to [N, G, M] for local and fixed parameters, to [N, G] for group parameters
             and to [N] for problem parameters. Values of fitted parameters are the initial guesses
    local : names of the parameters fitted for every curve (e.g. ['rate', 'offset', 'beta'])
    group : names of the parameters fitted for every group, shared by its M curves (e.g. one value per pixel)
    glob : names of the parameters fitted for every problem, shared by all its curves
    bounds : dict {name: (min, max)} for fitted parameters (no bounds if not given). Parameters at a bound
             are kept there while their steps point outwards (active set, see _bounded_step())
    max_iter, ftol, xtol : stops after max_iter iterations (not converged), or when the relative decrease of the cost
             is below ftol, or when the steps of all parameters are below xtol * (|value| + xtol)

    Returns
    -------
    vals : dict {name: array}, values of all parameters (arrays [N, G, M], [N, G] for group and [N] for problem parameters)
    info : dict with 'rss' [N, G, M] and 'n' [N, G, M] (sum of squared residuals and number of data of each curve),
           unscaled covariances at the solution 'cov_local' [N, G, M, kl, kl] (only without group and problem parameters),
           'cov_group' [N, G, kp, kp] and 'cov_glob' [N, kg, kg], 'converged' [N]
    """
    N, G, M, K = y.shape
    local, group, glob = list(local), list(group), list(glob)
    bounds = {} if bounds is None else bounds
    vals = {}
    for name in ['rate', 'offset'] + list(model.params):
        shape = (N,) if name in glob else ((N, G) if name in group else (N, G, M))
        vals[name] = np.array(np.broadcast_to(np.asarray(values[name], dtype=float), shape))
    info = {'rss': np.full((N, G, M), np.nan), 'n': np.count_nonzero(w, axis=3),
            'cov_local': np.full((N, G, M, len(local), len(local)), np.nan),
            'cov_group': np.full((N, G, len(group), len(group)), np.nan),
            'cov_glob': np.full((N, len(glob), len(glob)), np.nan), 'converged': np.zeros(N, dtype=bool)}
    chunk = max(1, _LM_CHUNK_POINTS // max(1, G * M * K))
    for start in range(0, N, chunk):
        sl = slice(start, min(N, start + chunk))
        prob = _LMProblem(y[sl], w[sl], x[sl], q, model, local, group, glob)
        cur = {name: vals[name][sl].copy() for name in vals}
        info['converged'][sl] = _lm_core(prob, cur, bounds, max_iter, ftol, xtol)
        r, Jl, Jp, Jg = prob.Evaluate(np.arange(prob.y.shape[0]), cur, jac=True)
        info['rss'][sl] = np.sum(r * r, axis=3)
        info['cov_local'][sl], info['cov_group'][sl], info['cov_glob'][sl] = _lm_covariances(Jl, Jp, Jg)
        for name in vals:
            vals[name][sl] = cur[name]
    return vals, info

def _compress_curves(w, *arrays):
    """Moves the data of each curve (last axis, w True) to its beginning, and truncates the curves to the longest one

    Returns w and arrays (broadcast to the shape of w), compressed
    """
    k = int(np.max(np.count_nonzero(w, axis=-1))) if w.size > 0 else 0
    order = np.argsort(~w, axis=-1, kind='stable')[..., :max(k, 1)]
    return [np.take_along_axis(np.broadcast_to(a, w.shape), order, axis=-1) for a in (w,) + arrays]

def _curve_stats(w, x):
    """Number of data at nonzero delay, of distinct delays and boolean 'all delays equal' (within 1e-9), per curve (last axis)"""
    xs = np.sort(np.where(w, x, np.inf), axis=-1)
    valid = np.isfinite(xs)
    distinct = valid.copy()
    distinct[..., 1:] &= (xs[..., 1:] != xs[..., :-1])
    n_nz = np.count_nonzero(w & (x != 0), axis=-1)
    xmax = np.max(np.where(w, x, -np.inf), axis=-1, initial=-np.inf)
    xmin = np.min(np.where(w, x, np.inf), axis=-1, initial=np.inf)
    with np.errstate(invalid='ignore'):
        all_equal = (xmax - xmin) <= 1e-9 * np.maximum(np.abs(xmax), np.abs(xmin))
    return n_nz, np.count_nonzero(distinct, axis=-1), all_equal

def _grid_rate_guess(y, w, x, q, model, values, offset, n_grid=40):
    """Initial guess of the rate of curves [N, K]: best of n_grid log-spaced rates, giving q*displacements
    up to model.MaxDr() at the shortest nonzero delay. values: dict {name: array [N]}; offset: array [N]"""
    xmin = np.min(np.where(w & (x != 0), np.abs(x), np.inf), axis=-1, initial=np.inf)
    vb = {name: np.asarray(values[name], dtype=float)[:, None] for name in model.params}
    with np.errstate(divide='ignore', invalid='ignore'):
        rmax = model.MaxDr(np.asarray(values.get('beta', 1.0), dtype=float)) / (q * xmin)
    best_cost = np.full(len(xmin), np.inf)
    best_rate = np.full(len(xmin), np.nan)
    with np.errstate(invalid='ignore', over='ignore'):
        for f in np.logspace(-4, 0, n_grid):
            rate = rmax * f
            c = model(rate[:, None] * x + offset[:, None], q, **vb)
            cost = np.sum(np.where(w, np.square(c - y), 0.0), axis=-1)
            better = cost < best_cost
            best_cost = np.where(better, cost, best_cost)
            best_rate = np.where(better, rate, best_rate)
    return best_rate

def _fit_corr_curves(y, w, x, q, model, values, free, fit_offset, offset, bounds, rate_guess=None, grid_nonpositive=False,
                     artificial=None):
    """Nonlinear fits of independent curves of correlations, with a constant rate

    Parameters
    ----------
    y, w, x : arrays [N, L]: correlations, data to fit (boolean) and (signed) time delays
    values : dict {name: array [N]}, values of the parameters of the model (initial guesses for those in free)
    free : names of parameters of the model fitted with the rate
    fit_offset : if True, fit the offset, otherwise fix it to offset (array [N])
    rate_guess : None (from the inverted correlations, or a grid search if they cannot be inverted), or array [N]
    grid_nonpositive : if True, initial rates <= 0 from the inverted correlations are replaced by a grid search, as
             they are if free is not empty: the Jacobian of the rate vanishes at rate=0, where a rate fitted with
             parameters of the model would remain. Use it when the rates are initial guesses of fits of the parameters
    artificial : None, or boolean array [N, L]: data that are not measurements (the correlation at zero delay
             of rate_timetrace()). They are fitted, but not counted in the degrees of freedom of the errors

    Returns
    -------
    dict with arrays [N]: 'rate', 'offset', 'rate_err', 'offset_err', 'rss', 'n', 'converged', 'params' and 'params_err'
    (dicts {name: array [N]} for names in free). NaN for curves without enough data (at least one delay
    different from 0, and as many distinct delays as fitted parameters; with the offset fixed to 0, the model
    is even in the delay and does not depend on the rate at zero delay: only distinct nonzero absolute delays count)
    """
    N = y.shape[0]
    local = ['rate'] + (['offset'] if fit_offset else []) + list(free)
    n_nz, n_distinct, _ = _curve_stats(w, x)
    offset = np.zeros(N) if fit_offset else np.broadcast_to(np.asarray(offset, dtype=float), (N,))
    if not fit_offset:
        n_distinct = np.where(offset == 0, _curve_stats(w & (x != 0), np.abs(x))[1], n_distinct)
    ok = (n_nz > 0) & (n_distinct >= len(local))
    w = w & ok[:, None]
    n_artificial = np.zeros(N, dtype=int) if artificial is None else np.count_nonzero(w & artificial, axis=-1)
    wc, yc, xc = _compress_curves(w, y, np.where(w, x, 0.0))
    values = {name: np.broadcast_to(np.asarray(values[name], dtype=float), (N,)) for name in model.params}
    if rate_guess is None:
        # Initial guess: linear fit of displacements from inverted correlations
        dr = model.Invert(yc, q, **{name: values[name][:, None] for name in model.params}) * np.sign(xc)
        guess = _linear_fits(xc, dr - offset[:, None], wc, 'lstsq_wint' if fit_offset else 'lstsq', axis=-1)
        rate0 = guess['rate']
        off0 = np.where(np.isfinite(guess['offset']), guess['offset'], 0.0) if fit_offset else offset
    else:
        rate0 = np.broadcast_to(np.asarray(rate_guess, dtype=float), (N,)).copy()
        off0 = offset
    bad = ok & ~np.isfinite(rate0)
    if rate_guess is None and (grid_nonpositive or len(free) > 0):
        # e.g. all correlations above the initial d0, inverted into zero displacements
        with np.errstate(invalid='ignore'):
            bad |= ok & (rate0 <= 0)
    if np.any(bad):
        rate0 = rate0.copy()
        off0 = np.array(off0)
        off0[bad] = 0.0 if fit_offset else offset[bad]
        rate0[bad] = _grid_rate_guess(yc[bad], wc[bad], xc[bad], q, model, {name: values[name][bad] for name in values}, off0[bad])
    init = {name: values[name][:, None, None] for name in model.params}
    init['rate'] = np.where(ok, rate0, 0.0)[:, None, None]
    init['offset'] = np.asarray(off0, dtype=float)[:, None, None]
    bounds = {name: bounds[name] for name in free}
    vals, info = _lm_fit(yc[:, None, None], wc[:, None, None], xc[:, None, None], q, model, init, local, bounds=bounds)
    vals = {name: v[:, 0, 0] for name, v in vals.items()}
    converged = info['converged']
    info = {key: info[key][:, 0, 0] for key in ['n', 'rss', 'cov_local']}
    rate, fit_off = vals['rate'], vals['offset']
    # The model is even in rate*x+offset: report the solution with a positive rate
    flip = (rate < 0) & (fit_offset | (fit_off == 0))
    rate = np.where(flip, -rate, rate)
    fit_off = np.where(flip & fit_offset, -fit_off, fit_off)
    n = info['n']
    n_dof = n - n_artificial
    rss = info['rss']
    with np.errstate(invalid='ignore', divide='ignore'):
        s2 = np.where(n_dof > len(local), rss / (n_dof - len(local)), np.nan)
        err = np.sqrt(np.diagonal(info['cov_local'], axis1=-2, axis2=-1) * s2[:, None])
    bad = ~ok | ~np.isfinite(rss)
    nan_if_bad = lambda a: np.where(bad, np.nan, a)
    res = {'rate': nan_if_bad(rate), 'rss': nan_if_bad(rss), 'n': np.where(ok, n, 0), 'rate_err': nan_if_bad(err[:, 0]),
           'offset': np.where(bad & fit_offset, np.nan, fit_off), 'offset_err': nan_if_bad(err[:, 1]) if fit_offset else np.full(N, np.nan),
           'converged': converged | bad, 'params': {}, 'params_err': {}}
    for j, name in enumerate(free):
        res['params'][name] = nan_if_bad(vals[name])
        res['params_err'][name] = nan_if_bad(err[:, local.index(name)])
    return res

def fit_rate_corr(dt, corr, corr_model='parabolic', q=1.0, params=None, offset=0.0, rate_guess=None, n_grid=40):
    """Nonlinear least-squares fit of correlation data at different time delays, with a constant rate:

        corr = baseline + (d0 - baseline) * g(q * (rate * dt + offset))

    This is the same model of the linear fit of displacements dr = rate * dt + offset (fit_rate_displ(),
    on correlations inverted into displacements), but the residuals are minimized on correlations,
    without inversion. The parameters of the model can be fitted together with the rate

    Parameters
    ----------
    dt : 1D array of time delays (signed, if lagtimes are signed)
    corr : 1D array of correlation data, same length as dt. NaNs are ignored
    corr_model : CorrModel, or its name
    q : scattering vector (float), in units of inverse displacements
    params : parameters of the model (see validate_params()). Parameters with mode 'free' are fitted
             (for a single curve, modes 'pixel' and 'global' are the same as 'free'), within their bounds
    offset : float or None. Displacement at zero delay (intercept of the linear model):
             if None, it will be fitted together with the rate. Otherwise, it will be kept fixed to the given value
    rate_guess : initial guess for the rate. If None, the best of n_grid log-spaced rates, giving
             q*displacements up to CorrModel.MaxDr() at the shortest (nonzero) delay

    Returns
    -------
    dict with
        'rate' : best fit rate (NaN if data are not enough to fit: at least a nonzero delay, and as many
                 distinct delays as fitted parameters; with offset=0, delays of opposite signs count once).
                 The positive solution is given if offset is fitted or 0
        'offset' : best fit (or fixed) offset
        'rss' : sum of squared residuals
        'rate_err', 'offset_err' : standard errors, estimated from the Jacobian of the fit
                 (NaN if there are no more data than fitted parameters, or if the offset is fixed)
        'params' : dict {name: value} of all parameters of the model (fitted or fixed)
        'params_err' : dict {name: standard error} of the fitted parameters
        'n' : number of data fitted
        'converged' : False if the fit stopped before converging: maximum number of iterations reached, or no step
                 decreasing the cost found (a warning is logged)
    """
    model = CorrModel(corr_model)
    specs = validate_params(model, params)
    free = _names_with_mode(specs, 'free', 'pixel', 'global')
    dt = np.asarray(dt, dtype=float)
    corr = np.asarray(corr, dtype=float)
    if dt.shape != corr.shape or dt.ndim != 1:
        raise ValueError('dt and corr must be 1D arrays of the same length ({0}, {1} given)'.format(dt.shape, corr.shape))
    w = (np.isfinite(dt) & np.isfinite(corr))[None]
    fit_offset = offset is None
    off = np.zeros(1) if fit_offset else np.array([float(offset)])
    values = {name: np.array([spec['value']]) for name, spec in specs.items()}
    if rate_guess is None:
        rate_guess = _grid_rate_guess(np.where(w, corr, 0.0), w, np.where(w, dt, 0.0), q, model, values, off, n_grid=n_grid)
    bounds = {name: spec['bounds'] for name, spec in specs.items()}
    res = _fit_corr_curves(corr[None], w, np.where(w, dt[None], 0.0), q, model, values, free, fit_offset, off, bounds, rate_guess=rate_guess)
    out = {key: float(res[key][0]) for key in ['rate', 'offset', 'rss', 'rate_err', 'offset_err']}
    out['n'] = int(res['n'][0])
    out['params'] = {name: (float(res['params'][name][0]) if name in free else spec['value']) for name, spec in specs.items()}
    out['params_err'] = {name: float(res['params_err'][name][0]) for name in free}
    out['converged'] = bool(res['converged'][0])
    if not out['converged']:
        logger.warning('fit_rate_corr(): the fit of correlations did not converge')
    return out


# --------------------------------------------------------------------------
# Rate varying in time: quasi-stationary analysis (one fit per time)
# --------------------------------------------------------------------------

def _before_long_hole(seq, max_holes):
    """True at the positions (along axis 0) before the first run of more than max_holes consecutive False"""
    if seq.shape[0] == 0:
        return seq.copy()
    c = np.cumsum(~seq, axis=0)
    # Holes counted since the last True value
    run = c - np.maximum.accumulate(np.where(seq, c, 0), axis=0)
    return np.cumsum(run > max_holes, axis=0) == 0

def tune_lag_mask(try_mask, lagzero_idx, mask_opening=None, consec_only=True, max_holes=0, symm_only=False, signed_lags=False,
                  corrdata=None, generous_cutoff=0.0, axis=0):
    """Selects the time delays used to fit the rate at every time (see rate_timetrace())

    Parameters
    ----------
    try_mask : boolean array, with time delays (arranged as by signed_timetrace()) along axis.
               First guess for the mask (e.g. correlations above a cutoff). It can have other axes
               (e.g. time, pixel): every 1D slice along axis is processed independently
    lagzero_idx : index of zero lag (separating negative from positive time delays)
    mask_opening, consec_only, max_holes, symm_only, signed_lags : see rate_timetrace()
    corrdata : float array, optional, same shape as try_mask. Correlation data:
               they are used if the final mask is too short, to slightly relax the correlation threshold
    generous_cutoff : relaxed threshold used with corrdata
    axis : axis of the time delays

    Returns
    -------
    use_mask : boolean array, same shape as try_mask. Mask to be used for the fits
    """
    try_mask = np.moveaxis(np.asarray(try_mask, dtype=bool), axis, 0)
    if corrdata is not None:
        corrdata = np.moveaxis(np.asarray(corrdata), axis, 0)
    n_lag = try_mask.shape[0]
    z = int(lagzero_idx)
    temp_mask = try_mask.copy()
    if mask_opening is not None:
        # Remove thresholding noise by removing N-lag-wide unmasked domains: use the widest opening
        # (N from mask_opening down to 3) leaving more than 2 delays in the mask
        # NOTE: up to version 1.1, the number of delays was checked on the mask before the opening,
        #       so that N=mask_opening was always used
        todo = np.count_nonzero(try_mask, axis=0) > 2
        for cur_open_range in range(int(mask_opening), 2, -1):
            if not np.any(todo):
                break
            structure = np.ones((cur_open_range,) + (1,) * (try_mask.ndim - 1), dtype=bool)
            cur_mask_denoise = nd.binary_opening(try_mask, structure=structure)
            cur_ok = todo & (np.count_nonzero(cur_mask_denoise, axis=0) > 2)
            temp_mask = np.where(cur_ok, cur_mask_denoise, temp_mask)
            todo &= ~cur_ok
    if consec_only:
        use_mask = np.zeros_like(temp_mask)
        # Positive delays, from lagzero_idx+1 on, and negative delays, from lagzero_idx backwards
        use_mask[z+1:] = temp_mask[z+1:] & _before_long_hole(temp_mask[z+1:], max_holes)
        use_mask[z::-1] = temp_mask[z::-1] & _before_long_hole(temp_mask[z::-1], max_holes)
    else:
        use_mask = temp_mask

    if symm_only:
        n_pos = n_lag - 1 - z
        r_max = min(z, n_pos)
        if r_max > 0:
            cur_both = use_mask[z+1:z+1+r_max] & use_mask[z-r_max:z][::-1]
            use_mask[z+1:z+1+r_max] = cur_both
            use_mask[z-r_max:z] = cur_both[::-1]
        # Delays without a counterpart of opposite sign (up to version 1.1, only positive ones were removed)
        use_mask[z+1+r_max:] = False
        use_mask[:z-r_max] = False

    # Only use zero lag correlation when dealing with signed lagtimes
    use_mask[z] = signed_lags

    few = np.count_nonzero(use_mask, axis=0) <= 1
    if np.any(few):
        use_mask[z] |= few
        # Eventually use correlation data, if available:
        # if there are not enough useful correlation values, check if the first available lagtimes
        # can be used at least with a generous cutoff
        if corrdata is not None:
            with np.errstate(invalid='ignore'):
                if (z+1 < n_lag):
                    use_mask[z+1] |= few & (corrdata[z+1] > generous_cutoff)
                if (z > 0):
                    use_mask[z-1] |= few & (corrdata[z-1] > generous_cutoff)

    return np.moveaxis(use_mask, 0, axis)

def signed_timetrace(corr, lags, dt=1.0, times=None):
    """Arranges correlations c(t, t+tau) [lag, time] with both signs of the time delay,
    as CorrMaps.GetCorrTimetrace(lagFlip='BOTH'): for every time t, the correlations with
    earlier times, c(t-tau, t) ("flipped" delays), and with later times, c(t, t+tau)

    Parameters
    ----------
    corr : array [lag, time], or [..., lag, time] (e.g. [pixel, lag, time]): element [..., i, j] correlates
           times j and j+lags[i]
    lags : time delays, in samples (positive integers. Zero delays are discarded)
    dt : time between samples (used if times is None)
    times : None, or 1D array with the time of every sample, for non-uniform sampling

    Returns
    -------
    corr_signed : array [..., 2m+1, time]: rows are delays -lags[m-1], ..., -lags[0], 0, lags[0], ..., lags[m-1]
                  (lags sorted in ascending order), 1 at zero delay, NaN where the pair is not available
    lag_list : list of the 2m+1 delays (absolute values, in samples)
    lag_flip : list of 2m+1 booleans, True for negative delays
    delays : 2D array [2m+1, time] with the time delays (absolute values, in units of dt or times)
    """
    corr = np.asarray(corr, dtype=float)
    lags = np.asarray(lags, dtype=int)
    if (corr.ndim < 2 or corr.shape[-2] != len(lags)):
        raise ValueError('corr must be an array [..., lag, time] with one row per lag ({0} lags, shape {1} given)'.format(len(lags), corr.shape))
    keep = lags > 0
    corr, lags = corr[..., keep, :], lags[keep]
    order = np.argsort(lags, kind='stable')
    corr, lags = corr[..., order, :], lags[order]
    n_lag, n_t = corr.shape[-2:]
    uniform = times is None
    if not uniform:
        times = np.asarray(times, dtype=float)
        if times.shape != (n_t,):
            raise ValueError('times must have one element per time ({0} given, {1} needed)'.format(times.shape, n_t))
    corr_signed = np.full(corr.shape[:-2] + (2*n_lag+1, n_t), np.nan)
    delays = np.full((2*n_lag+1, n_t), np.nan)
    corr_signed[..., n_lag, :] = 1.0
    delays[n_lag] = 0.0
    for i, lag in enumerate(lags):
        if lag >= n_t:
            continue
        cur_delays = np.full(n_t-lag, lag * float(dt)) if uniform else (times[lag:] - times[:-lag])
        # c(t, t+tau)
        corr_signed[..., n_lag+1+i, :n_t-lag] = corr[..., i, :n_t-lag]
        delays[n_lag+1+i, :n_t-lag] = cur_delays
        # c(t-tau, t)
        corr_signed[..., n_lag-1-i, lag:] = corr[..., i, :n_t-lag]
        delays[n_lag-1-i, lag:] = cur_delays
    lag_list = [int(l) for l in lags[::-1]] + [0] + [int(l) for l in lags]
    lag_flip = [True]*n_lag + [False]*(n_lag+1)
    return corr_signed, lag_list, lag_flip, delays

def _running_offsets(offset, fallback):
    """Offsets of the fits where the offset cannot be fitted, at every time (last axis): mean of the finite offsets
    at previous times (including those of previous fallback times), or 0 if there are none"""
    res = np.zeros(offset.shape)
    tot = np.zeros(offset.shape[:-1])
    num = np.zeros(offset.shape[:-1])
    for tidx in range(offset.shape[-1]):
        cur_mean = np.where(num > 0, tot / np.maximum(num, 1), 0.0)
        res[..., tidx] = cur_mean
        cur_val = np.where(fallback[..., tidx], cur_mean, offset[..., tidx])
        cur_ok = np.isfinite(cur_val)
        tot += np.where(cur_ok, cur_val, 0.0)
        num += cur_ok
    return res

def _arrange_timetraces(corr, lags, dt, lag_flip, times):
    """Correlations [pixel, delay, time] with both signs of the delays and a zero delay, for rate_timetrace()

    Returns corr (new float array), delays [delay, time] (absolute values), lags, lag_flip, index of zero delay
    """
    if lag_flip is None:
        corr, lags, lag_flip, delays = signed_timetrace(corr, lags, dt=dt, times=times)
        corr[:, ~np.isfinite(delays)] = np.nan
    else:
        if times is not None:
            raise ValueError('times can only be used with correlations c(t, t+tau) [lag, time] (lag_flip=None)')
        corr = np.array(corr, dtype=float)
        lags = np.asarray(lags)
        if corr.shape[1] != len(lags):
            raise ValueError('corr must have one row per delay ({0} delays, shape {1} given)'.format(len(lags), corr.shape))
        lag_flip = np.broadcast_to(np.asarray(lag_flip, dtype=bool), lags.shape)
        if not np.any(lags == 0):
            # No zero delay (e.g. correlation maps without d0, not saved or not coarse-grained):
            # add it after the flipped delays, which come first
            zero_lidx = int(np.count_nonzero(lag_flip))
            corr = np.insert(corr, zero_lidx, 1.0, axis=1)
            lags = np.insert(lags, zero_lidx, 0)
            lag_flip = np.insert(lag_flip, zero_lidx, False)
        delays = np.multiply(np.abs(np.asarray(lags, dtype=float))[:, np.newaxis], dt) * np.ones((1, corr.shape[2]))
    lags = np.asarray(lags)
    lag_flip = np.asarray(lag_flip, dtype=bool)
    return corr, delays, lags, lag_flip, int(np.flatnonzero(lags == 0)[0])

def _estimate_shared(corr, mask, x, q, model, specs, fit_offset):
    """Estimates the parameters with modes 'pixel' and 'global' by nonlinear fits of correlations

    The parameters are fitted together with one rate (and offset, and 'free' parameters) per time and pixel:
    one joint fit of all times of every pixel, or, with 'global' parameters, of all pixels and times
    (Levenberg-Marquardt, solving the normal equations by Schur complements: see _lm_step())

    Parameters
    ----------
    corr, mask : arrays [pixel, delay, time]: correlations and data to fit
    x : array [delay, time] of time delays (signed if lags are signed)
    specs : specifications of the parameters (from validate_params())
    fit_offset : fit the offset at every time

    Returns
    -------
    values : dict {name: value}: arrays [pixel] for 'pixel' parameters, floats otherwise
    errors : dict {name: standard error} of 'pixel' (arrays) and 'global' parameters
    """
    n_px, n_lag, n_t = corr.shape
    pixel = _names_with_mode(specs, 'pixel')
    glob = _names_with_mode(specs, 'global')
    free = _names_with_mode(specs, 'free')
    bounds = {name: spec['bounds'] for name, spec in specs.items()}
    local = ['rate'] + (['offset'] if fit_offset else []) + free
    y = np.moveaxis(corr, 1, -1)
    w = np.moveaxis(mask, 1, -1)
    xx = np.broadcast_to(x.T[np.newaxis], y.shape)
    # Times with too few data to fit the local parameters are not used (as in _fit_corr_curves(): without offset,
    # the model is even in the delay)
    n_nz, n_distinct, _ = _curve_stats(w, xx if fit_offset else np.abs(xx))
    w = w & ((n_nz > 0) & (n_distinct >= len(local)))[..., None]
    wc, yc, xc = _compress_curves(w, y, np.where(w, xx, 0.0))
    n_k = yc.shape[-1]
    values = {name: spec['value'] for name, spec in specs.items()}

    # Initial rates and offsets: fits of every time with the initial values of the parameters
    # (initial rates <= 0 are not used: a rate at 0 could not move in the joint fit, see _fit_corr_curves())
    first = _fit_corr_curves(yc.reshape(n_px*n_t, n_k), wc.reshape(n_px*n_t, n_k), xc.reshape(n_px*n_t, n_k), q, model,
                             {name: np.full(n_px*n_t, values[name]) for name in model.params}, [], fit_offset,
                             np.zeros(n_px*n_t), bounds, grid_nonpositive=True)
    init = {name: np.full((n_px, n_t), values[name]) for name in model.params}
    init['rate'] = np.where(np.isfinite(first['rate']), first['rate'], 0.0).reshape(n_px, n_t)
    init['offset'] = np.where(np.isfinite(first['offset']), first['offset'], 0.0).reshape(n_px, n_t)
    errors = {}
    if len(glob) > 0:
        # One problem: all pixels (groups) and times (curves)
        init = {name: v[np.newaxis] for name, v in init.items()}
        for name in pixel:
            init[name] = np.full((1, n_px), values[name])
        for name in glob:
            init[name] = np.array([values[name]])
        fit, info = _lm_fit(yc[np.newaxis], wc[np.newaxis], xc[np.newaxis], q, model, init, local, pixel, glob, bounds)
        n_data = np.sum(info['n'])
        has_data = np.count_nonzero(info['n'][0] > 0, axis=1) > 0
        dof = n_data - np.count_nonzero(info['n'] > 0) * len(local) - np.count_nonzero(has_data) * len(pixel) - len(glob)
        s2 = np.nansum(info['rss']) / dof if dof > 0 else np.nan
        for j, name in enumerate(glob):
            values[name] = float(fit[name][0])
            errors[name] = float(np.sqrt(info['cov_glob'][0, j, j] * s2))
        for j, name in enumerate(pixel):
            values[name] = fit[name][0]
            errors[name] = np.where(has_data, np.sqrt(info['cov_group'][0, :, j, j] * s2), np.nan)
        if not info['converged'][0]:
            logger.warning('Joint fit of global parameters ' + str(glob) + ' did not converge')
    else:
        # One problem per pixel, with one group of curves (the times)
        init = {name: v[:, np.newaxis] for name, v in init.items()}
        for name in pixel:
            init[name] = np.full((n_px, 1), values[name])
        fit, info = _lm_fit(yc[:, np.newaxis], wc[:, np.newaxis], xc[:, np.newaxis], q, model, init, local, pixel, (), bounds)
        n_data = np.sum(info['n'], axis=(1, 2))
        n_curves = np.count_nonzero(info['n'] > 0, axis=(1, 2))
        with np.errstate(invalid='ignore', divide='ignore'):
            dof = n_data - n_curves * len(local) - len(pixel)
            s2 = np.where(dof > 0, np.nansum(info['rss'], axis=(1, 2)) / dof, np.nan)
            for j, name in enumerate(pixel):
                values[name] = fit[name][:, 0]
                errors[name] = np.where(n_curves > 0, np.sqrt(info['cov_group'][:, 0, j, j] * s2), np.nan)
        if not np.all(info['converged']):
            logger.warning('Joint fit of pixel parameters ' + str(pixel) + ' did not converge for {0} of {1} pixels'.format(
                           np.count_nonzero(~info['converged']), n_px))
    return values, errors

def rate_timetrace(corr, lags, dt=1.0, lag_flip=None, times=None, corr_model='parabolic', q=1.0, params=None,
                   signed_lags=False, symm_only=False, consec_only=True, max_holes=0, mask_opening=None,
                   conservative_cutoff=0.3, generous_cutoff=0.15, method='lstsq', fit_corr=False, fit_yrange=None,
                   full_output=False):
    """Rate as a function of time from time-resolved correlations, under the quasi-stationary assumption

    At every time t, the rate is assumed constant over the time delays used: correlations are fitted with
    the model of a constant rate, g(q*(rate*tau + offset)). This holds if the rate changes slowly compared to
    the correlation time. By default (fit_corr=False), correlations are converted into displacements dr
    (inverting the model, see CorrModel.Invert()), and the rate is the slope of a linear fit of dr as a function
    of the time delay (fit_rate_displ()). With fit_corr=True, correlations are fitted directly (fit_rate_corr()).
    Correlations with both earlier and later times are used, so that the rate is centered on t (see symm_only).
    The selection of the time delays fitted at every time is done by tune_lag_mask().
    Parameters of the model can be fixed or fitted (see params). All pixels and times are processed at once.

    This is the analysis of every pixel by RateMaps

    Parameters
    ----------
    corr : array of correlations, [lag, time] for one time-resolved correlation, or [pixel, lag, time] for many.
           If lag_flip is None: c(t, t+tau) (element [i, j] correlates times j and j+lags[i]),
           e.g. a cI file of ROIproc (transposed) or the output of compute_displ_multilag() through a model.
           Otherwise, correlations arranged with both signs of the time delays, as given by
           CorrMaps.GetCorrTimetrace(lagFlip='BOTH') or signed_timetrace(), with zero delay in the central row
    lags : time delays, in samples (positive integers if lag_flip is None; lagList of GetCorrTimetrace otherwise)
    dt : time between samples (physical units: rates are in units of 1/dt)
    lag_flip : None, or list of booleans (True for negative delays), as given by GetCorrTimetrace(lagFlip='BOTH').
               Without negative delays (all False), only correlations with later times are fitted
    times : None, or 1D array with the time of every sample, for non-uniform sampling (only if lag_flip is None)
    corr_model : model relating correlations and displacements: CorrModel, or its name ('parabolic'|'affine'|'strexp')
    q : scattering vector. Rates are in units of 1/q per unit time (velocities for 'parabolic' and 'affine').
        With q=1 and 'strexp', the rate is the relaxation rate
    params : parameters of the model d0, baseline (and beta for 'strexp'): see validate_params() and the module docstring.
             Default: d0=1, baseline=0, beta=1, fixed. Modes:
             'fixed' : the given value is used
             'free' : fitted at every time (and pixel) with the rate. Needs fit_corr=True; bounds are recommended,
                      since each time has few delays
             'pixel' : one value per pixel, shared by all times
             'global' : one value for all pixels and times (the same as 'pixel' for a single correlation timetrace)
             'pixel' and 'global' parameters are estimated first, by nonlinear fits of correlations (one joint fit of all
             times of every pixel or, with 'global' parameters, of all pixels and times). Then, rates are
             fitted at every time with those values fixed (in the inversion of correlations if fit_corr=False)
    signed_lags : if True, lagtimes will have a positive or negative sign according to whether
                the current time is the first one or the second one correlated
                In this case, displacements will also be assigned the same sign as the lag
                otherwise, we will work with absolute values only
                Working with absolute values will "flatten" the linear fits, reducing slopes and increasing intercepts
                It does a much better job accounting for noise contributions to corr(tau->0)
                if signed_lags==False, the artificial correlation value at lag==0 will not be processed
                (it is highly recommended to set signed_lags to False)
    symm_only : only considers time delays for which both positive and negative data are available.
                If symm_only==True, the rate at t is evaluated using data actually centered on t.
                Ignored without negative delays (lag_flip all False)
    consec_only : if True only select correlation chunk with consecutive True value of the mask around tau=0
                Note: it is highly recommended to use consec_only==True
    max_holes : integer, only used if consec_only==True.
                Largest hole to be ignored before chunk is considered as discontinued
    mask_opening : None or integer > 2.
                if not None, apply binary_opening to the mask as a function of lagtime
                This removes thresholding noise by removing N-lag-wide unmasked domains, with N the largest
                value <= mask_opening leaving more than 2 time delays in the mask
    conservative_cutoff : only consider correlation data above this threshold value
    generous_cutoff : when correlations above conservative_cutoff are not enough for linear fitting,
                include first lagtimes provided correlation data is above this more generous threshold
                Note: for parabolic profiles, the first correlation minimum is 0.083,
                the first maximum after that is 0.132. Don't go below that!
                Both cutoffs apply to correlations, whatever the parameters d0 and baseline of the model
    method : 'linfit'|'lstsq'|'lstsq_wint'|'mean' (see fit_rate_displ())
                'linfit' and 'lstsq_wint' fit the offset (with fit_corr=True too), 'lstsq' sets it to 0,
                'mean' cannot be used with fit_corr=True. When all delays used at a time are equal, the offset
                cannot be fitted: the average of the offsets at the previous times is used
    fit_corr : if False, fit displacements obtained by inverting correlations (see above).
                if True, skip the inversion and fit correlations with a nonlinear least-squares fit
                (a warning gives the number of fits that did not converge, if any)
    fit_yrange : None or [min, max]. If set, only fit data in this range. min or max can be None (no bound)
                if fit_corr==False, range of displacements (absolute values, in units of 1/q)
                if fit_corr==True, range of correlation values
                The range restricts the data selected with conservative_cutoff and generous_cutoff
    full_output : if True, return a dict with all results (see below)

    Returns
    -------
    rate : array [time] (or [pixel, time]), rate as a function of time (NaN where it cannot be fitted)
    if full_output, a dict with
        'rate' : as above
        'offset' : intercepts of the fits (displacement at zero delay)
        'rate_err' : standard errors on the rates ('mean': standard error on the average of point-wise slopes)
        'offset_err' : standard errors on the offsets (NaN if the offset is not fitted)
        'rss' : sums of squared residuals, of displacements (fit_corr=False) or of correlations (fit_corr=True)
        'mask' : boolean array [delay, time] (or [pixel, delay, time]), data used in the fits
        'params' : dict {name: value} for every parameter of the model: arrays [time] (or [pixel, time]) for 'free'
                   parameters, floats (or arrays [pixel]) for 'pixel' parameters, floats otherwise
        'params_err' : dict {name: standard error} for the fitted parameters (same shapes as in 'params')
        'lags', 'lag_flip', 'delays' : time delays fitted (absolute values in samples, True for negative
                   delays, and [delay, time] array of absolute delays in units of dt), arranged as the rows of mask
    """
    model = CorrModel(corr_model)
    specs = validate_params(model, params)
    method, fit_yrange = _validate_process_options(method, fit_corr, fit_yrange, specs)
    # No conversion here: _arrange_timetraces() makes a float copy (e.g. of float32 maps)
    corr = np.asarray(corr)
    if corr.ndim not in [2, 3]:
        raise ValueError('corr must be a 2D array [lag, time] or a 3D array [pixel, lag, time] (shape {0} given)'.format(corr.shape))
    single = corr.ndim == 2
    if single:
        corr = corr[np.newaxis]
    corr, delays, lags, lag_flip, zero_lidx = _arrange_timetraces(corr, lags, dt, lag_flip, times)
    n_px, n_lag, n_t = corr.shape
    if not np.any(lag_flip):
        # One-sided data: no pairs of delays of both signs
        symm_only = False
    lagsign = np.where(lag_flip, -1.0, 1.0)
    x = delays * lagsign[:, np.newaxis] if signed_lags else delays
    values = {name: spec['value'] for name, spec in specs.items()}
    free = _names_with_mode(specs, 'free')
    fit_offset = method in ['linfit', 'lstsq_wint']

    # Set zero correlations to NaN. The zero delay is kept in the first mask, whatever the cutoff:
    # it starts the runs of consecutive negative delays (see tune_lag_mask())
    corr[corr == 0] = np.nan
    with np.errstate(invalid='ignore'):
        try_mask = corr > conservative_cutoff
    try_mask[:, zero_lidx, :] = True
    use_mask = tune_lag_mask(try_mask, zero_lidx, mask_opening, consec_only, max_holes, symm_only, signed_lags,
                             corrdata=corr, generous_cutoff=generous_cutoff, axis=1)

    shared_err = {}
    if len(_names_with_mode(specs, 'pixel', 'global')) > 0:
        # The artificial correlation at zero delay is not used to estimate the parameters
        est_mask = use_mask.copy()
        est_mask[:, zero_lidx, :] = False
        if fit_corr:
            est_mask &= _in_yrange(corr, fit_yrange)
        values, shared_err = _estimate_shared(corr, est_mask, x, q, model, specs, fit_offset)
    px_values = {name: (np.reshape(v, (n_px, 1)) if np.ndim(v) > 0 else v) for name, v in values.items()}

    # Row of zero delay: artificial correlation d0 (the value of every pixel, if estimated), fitted with signed_lags or if
    # there are too few data. It is not counted in the degrees of freedom of the errors
    corr[:, zero_lidx, :] = px_values['d0']
    artificial = (np.arange(n_lag) == zero_lidx)
    if specs['d0']['mode'] == 'free':
        # d0 fitted at every time: the artificial correlation (its initial value) would bias it
        use_mask[:, zero_lidx, :] = False

    if fit_corr:
        use_mask &= _in_yrange(corr, fit_yrange)
        y = np.moveaxis(corr, 1, -1).reshape(n_px*n_t, n_lag)
        w = np.moveaxis(use_mask, 1, -1).reshape(n_px*n_t, n_lag)
        xc = np.broadcast_to(x.T[np.newaxis], (n_px, n_t, n_lag)).reshape(n_px*n_t, n_lag)
        cur_values = {name: np.broadcast_to(v, (n_px, n_t)).reshape(-1) for name, v in px_values.items()}
        bounds = {name: spec['bounds'] for name, spec in specs.items()}
        n_nz, _, all_equal = _curve_stats(w, xc)
        fallback = (n_nz > 0) & all_equal & fit_offset
        res = _fit_corr_curves(y, w & ~fallback[:, None], xc, q, model, cur_values, free, fit_offset, np.zeros(n_px*n_t), bounds,
                               artificial=artificial[np.newaxis])
        if np.any(fallback):
            # Not enough lags to fit the offset: use the average of the offsets fitted at previous times
            fb_offset = _running_offsets(res['offset'].reshape(n_px, n_t), fallback.reshape(n_px, n_t)).reshape(-1)
            res_fb = _fit_corr_curves(y[fallback], w[fallback], xc[fallback], q, model, {name: v[fallback] for name, v in cur_values.items()},
                                      free, False, fb_offset[fallback], bounds, artificial=artificial[np.newaxis])
            for key in ['rate', 'offset', 'rate_err', 'rss', 'n', 'converged']:
                res[key][fallback] = res_fb[key]
            res['offset_err'][fallback] = np.nan
            for name in free:
                res['params'][name][fallback] = res_fb['params'][name]
                res['params_err'][name][fallback] = res_fb['params_err'][name]
        if not np.all(res['converged']):
            logger.warning('rate_timetrace(): {0} of {1} fits of correlations did not converge'.format(
                           np.count_nonzero(~res['converged']), np.count_nonzero(res['n'] > 0)))
        res = {key: (val.reshape(n_px, n_t) if key not in ['params', 'params_err'] else {name: v.reshape(n_px, n_t) for name, v in val.items()})
               for key, val in res.items()}
    else:
        # Invert the data selected only (parameters can be arrays, one value per pixel)
        dr = np.full(corr.shape, np.nan)
        dr[use_mask] = model.Invert(corr[use_mask], q, **{name: (np.broadcast_to(np.reshape(v, (n_px, 1, 1)), corr.shape)[use_mask]
                                                                 if np.ndim(v) > 0 else v) for name, v in values.items()})
        # Discard data that could not be inverted, or out of fit_yrange
        use_mask &= _in_yrange(dr, fit_yrange)
        if signed_lags:
            dr = dr * lagsign[:, np.newaxis]
        art = artificial[np.newaxis, :, np.newaxis]
        res = _linear_fits(x[np.newaxis], dr, use_mask, method, offset=0.0, axis=1, artificial=art)
        if np.any(res['fallback']):
            # Not enough lags to fit the intercept: use the average of the intercepts fitted at previous times
            res = _linear_fits(x[np.newaxis], dr, use_mask, method, offset=_running_offsets(res['offset'], res['fallback']), axis=1,
                               artificial=art)
        res['params'], res['params_err'] = {}, {}
    for key in ['fallback', 'n', 'converged']:
        res.pop(key, None)

    for name in model.params:
        if specs[name]['mode'] == 'free':
            continue
        res['params'][name] = values[name]
        if name in shared_err:
            res['params_err'][name] = shared_err[name]
    res['mask'] = use_mask
    if single:
        for key in ['rate', 'offset', 'rate_err', 'offset_err', 'rss', 'mask']:
            res[key] = res[key][0]
        for key in ['params', 'params_err']:
            res[key] = {name: (v[0] if np.ndim(v) > 0 else v) for name, v in res[key].items()}
    res['lags'] = lags
    res['lag_flip'] = lag_flip
    res['delays'] = delays
    if full_output:
        return res
    else:
        return res['rate']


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
    inverting correlations, see CorrModel.Invert()) are linear in the rate: D = A @ rate, with A given by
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

def fit_rate_regularized(corr, lags, dt=1.0, corr_model='parabolic', q=1.0, params=None, corr_range=None,
                         reg_param=1e-2, reg_order=2, fit_corr=True, nonneg=True, rate_guess=None, full_output=False):
    """Rate as a function of time from time-resolved correlations c(t, t+tau), fitting all times at once

    The model is c(t_j, t_j+tau_i) = baseline + (d0-baseline) * g(q * D[i, j]), with D = A @ rate the finite integrals
    of the rate (integral_operator(), compute_displ_multilag()). Unlike rate_timetrace(), this does not assume that the
    rate is constant over the time delays (quasi-stationary assumption), but it needs a regularization:
    a penalty on the roughness of the rate (finite differences of order reg_order), weighted by reg_param.

    fit_corr=False: correlations are inverted into displacements, which are fitted by linear least squares
                    (fit_rate_integrals()), weighted by |dc/dD| so that residuals are approximately those of
                    the correlations. Fast; correlations that cannot be inverted are discarded. Correlations
                    close to the baseline give noisy and biased displacements: exclude them with corr_range
                    (e.g. corr_range=[0.1, None])
    fit_corr=True: correlations are fitted directly (nonlinear least squares, scipy.optimize.least_squares),
                   starting from the result of fit_corr=False (or from rate_guess). Slower, but it uses all data
                   and does not amplify the noise of correlations close to d0

    The cost function is mean((c_model - c)^2) + reg_param * mean((L@rate)^2) / rate_scale^2,
    with rate_scale a typical rate (median of the inverted displacements divided by the delays).

    Parameters
    ----------
    corr : 2D array [lag, time]: element [i, j] correlates times j and j+lags[i]. NaNs are ignored
    lags : time delays, in samples (positive integers), one per row of corr
    dt : time between samples
    corr_model : CorrModel, or its name
    q : scattering vector. The rate is in units of 1/q per unit time (velocity for flows;
        relaxation rate for 'strexp' with q=1)
    params : values of the parameters of the model (see validate_params(); only fixed values)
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
    model = CorrModel(corr_model)
    values = _fixed_values(model, params)
    amp = values['d0'] - values['baseline']
    beta = values.get('beta', 1.0)
    max_dr = model.MaxDr(beta)
    mask = _in_yrange(corr, _validate_yrange(corr_range))
    mask[:, :] &= np.isfinite(compute_displ_multilag(np.zeros(n_t), lags))  # pairs within the measurement

    # Linear fit of inverted correlations (also initial guess for the nonlinear fit)
    qdr = model.Invert(np.where(mask, corr, np.nan), 1.0, **values)
    # Inversion is less accurate close to the end of the monotonic part of the model: discard those data
    with np.errstate(invalid='ignore'):
        qdr[(qdr >= 0.999 * max_dr)] = np.nan
    weights = np.abs(amp * model.ShapeDerivatives(qdr, beta)[1])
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
            return np.concatenate([norm * (model(A_valid @ x, q, **values) - c_valid), reg_weight * (L @ x)])

        def _jac(x):
            gprime = q * amp * model.ShapeDerivatives(q * (A_valid @ x), beta)[1]
            return sparse.vstack([sparse.diags(norm * gprime) @ A_valid, reg_weight * L], format='csr')

        fit_res = optimize.least_squares(_residuals, x0, jac=_jac, bounds=((0, np.inf) if nonneg else (-np.inf, np.inf)),
                                         method='trf', tr_solver='lsmr', x_scale=rate_scale)
        rate, success = fit_res.x, fit_res.success
        if not success:
            logger.warning('fit_rate_regularized(): nonlinear fit did not converge (' + str(fit_res.message) + ')')
    if full_output:
        corr_fit = model(compute_displ_multilag(rate, lags, dt), q, **values)
        corr_fit[~mask] = np.nan
        L = _diff_operator(n_t, reg_order)
        info = {'corr_fit': corr_fit,
                'chi2': float(np.nanmean(np.square(corr_fit - np.where(mask, corr, np.nan)))),
                'roughness': float(np.mean(np.square(L @ rate))) / rate_scale**2 if L.shape[0] > 0 else 0.0,
                'mask': mask,
                'success': bool(success)}
        return rate, info
    return rate
