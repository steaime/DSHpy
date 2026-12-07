"""Filters applied to raw speckle images, before computing correlations

Main application: removal of a smooth intensity envelope multiplying the speckle pattern,
such as low spatial frequency interference fringes slowly evolving in time:

    I(r,t) = F(r,t) * S(r,t)

where S is the speckle pattern and F is a smooth envelope (wavelength >> speckle size).
Correlations averaged on large ROIs (ROIproc, SALS) are biased by the spatial variance of F
within the ROI: if F evolves in time, this produces a spurious decay of the correlation function.
Correlation maps (CorrMaps) are much less sensitive, because intensities are normalized
by their average on a small kernel, on which F is almost constant.

The envelope is estimated with a normalized (masked) Gaussian convolution:

    L(r,t) = [G_sigma * (M I)](r,t) / [G_sigma * M](r)

where M is a mask of valid pixels: the normalization handles image edges and masked regions.
sigma has to be in between the speckle size and the envelope wavelength
(sigma ~ wavelength/15 is a good starting point, see EnvelopeDiagnostics).
To reduce the speckle noise in L, the envelope of image i can be averaged with the envelopes of
images i-N, ..., i+N (N = avg_halfwidth), with constant or Gaussian weights (avg_sigma),
provided that the envelope evolves slowly enough (see AveragingWindow and EstimateAveragingWindow).
Note that this improves the envelope, but not correlation functions (see EstimateAveragingWindow):
for correlation analysis, avg_halfwidth=0 (no average) is recommended.
Each image is then divided by its envelope:

    I'(r,t) = I(r,t) * R(r,t) / L(r,t)

where the reference R is either:
    - mode 'full': the spatial average of L(t). Corrected images are flat: static and evolving
                   modulations are both removed. Use it for dynamics.
    - mode 'fluct': the time-averaged envelope, rescaled to the spatial average of L(t).
                   Only temporal fluctuations of the envelope are removed, static intensity
                   profiles (illumination, I(q) in SALS) are preserved.

Notes
-----
- The envelope is assumed to multiply the speckle pattern. EnvelopeDiagnostics checks it:
  the local standard deviation of the intensity should be proportional to the local mean
- If the camera has an offset (dark), it has to be subtracted (dark parameter), otherwise
  the division does not flatten the image. The offset is added back to the corrected images
- Dividing by L also removes the speckle fluctuations at length scales larger than sigma,
  with a relative weight ~3*A/(4*pi*sigma^2), A being the speckle area in px^2.
  For homogeneous dynamics this reduces the contrast by a constant factor,
  which cancels out once correlations are normalized by d0
"""

import os
import sys
import math
import collections
import logging
import numpy as np
from scipy import ndimage

from DSH import Config as cf
from DSH import MIfile as MI
from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)


_valid_modes = ['full', 'fluct']


def _MinSigma(sigma):
    return float(np.min(np.atleast_1d(sigma)))

def _ImageSource(ImgSource):
    """Returns a function reading images, the number of images and the image shape

    Parameters
    ----------
    ImgSource : 3D array (img_num, rows, columns), or MIfile/MIstack object
    """
    if isinstance(ImgSource, np.ndarray):
        assert ImgSource.ndim == 3, 'Image stack should be a 3D array (shape {0} given)'.format(ImgSource.shape)
        return (lambda idx: ImgSource[idx]), int(ImgSource.shape[0]), tuple(int(s) for s in ImgSource.shape[1:])
    else:
        ImgSource.OpenForReading()
        return (lambda idx: ImgSource.GetImage(idx)), int(ImgSource.ImageNumber()), tuple(int(s) for s in ImgSource.ImageShape())

def _PrepareImage(image, dark=None):
    """Returns a float64 copy of image, eventually dark-subtracted"""
    res = np.array(image, dtype=np.float64)
    if dark is not None:
        res -= dark
    return res

def _ValidateMask(mask, shape):
    if mask is None:
        return None
    mask = np.asarray(mask, dtype=bool)
    assert mask.shape == tuple(shape), 'Mask shape {0} does not match image shape {1}'.format(mask.shape, tuple(shape))
    return mask

def _AxisProfile(Corr2D):
    """Average of a centered 2D (auto)correlation along the four axis directions, for lags 0, 1, ..."""
    c = Corr2D.shape[0] // 2
    return 0.25 * (Corr2D[c, c:] + Corr2D[c, c::-1] + Corr2D[c:, c] + Corr2D[c::-1, c])

def _FirstBelow(profile, threshold):
    """Index of the first element of a 1D profile smaller than threshold (len(profile)-1 if none is found)"""
    below = np.nonzero(profile < threshold)[0]
    if len(below) > 0:
        return int(below[0])
    else:
        return len(profile) - 1

def _ValidCrop(valid, max_size=512):
    """Crop of at most max_size x max_size px, centered on the bounding box of valid pixels (tuple of slices)"""
    crop = []
    for idxs in [np.flatnonzero(valid.any(axis=1)), np.flatnonzero(valid.any(axis=0))]:
        i0, i1 = int(idxs[0]), int(idxs[-1]) + 1
        if i1 - i0 > max_size:
            i0 = (i0 + i1) // 2 - max_size // 2
            i1 = i0 + max_size
        crop.append(slice(i0, i1))
    return tuple(crop)

def _SigmaYX(sigma):
    """(sigma_y, sigma_x) from a scalar or a 2-element sigma"""
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
    return (float(sigma[0]), float(sigma[-1]))

def _SpeckleSpectrum(hp_image, valid, sigma_hp, max_size=512, fit_range=6.0, fit_order=2):
    """Power spectrum of the relative speckle fluctuations dS, from h = I/L - 1, with L estimated with a Gaussian of width sigma_hp

    To first order, h = (1-G)*dS: the spectrum of dS is P_h/(1-G)^2, where G is the transfer function of the Gaussian filter.
    At small wavevectors (q < q_h = 0.25/sigma_hp), where the high-pass filter removed most of the signal and where the
    envelope dominates, the spectrum is extrapolated with a polynomial of order fit_order (speckle spectra are smooth,
    convex cones close to q=0: a linear extrapolation underestimates them), fitted to its radial profile between q_h and fit_range*q_h.
    The spectrum is computed with a Hann window, on a crop of at most max_size x max_size px

    Parameters
    ----------
    hp_image : 2D array with relative speckle fluctuations h = I/L - 1
    valid : 2D boolean array, pixels where h is defined
    sigma_hp : sigma of the Gaussian filter used to compute L. Scalar, or (sigma_y, sigma_x)
    max_size : maximum size of the crop
    fit_range : upper bound of the fitting range, in units of q_h (at most 0.45 cycles/px)
    fit_order : order of the polynomial used to extrapolate the spectrum at small wavevectors

    Returns
    -------
    PSD : 2D array (FFT order), normalized such that its average is the variance of dS,
          and its inverse FFT is the autocovariance of dS
    qy, qx : 2D arrays with wavevector components (cycles/px)
    lowq_fit : coefficients [a0, a1, ...] of the polynomial a0 + a1*q + ... used for q < q_h
    """
    crop = _ValidCrop(valid, max_size)
    v = valid[crop]
    window = np.outer(np.hanning(v.shape[0]), np.hanning(v.shape[1])) * v
    x = hp_image[crop]
    x = (x - np.sum(x * window) / np.sum(window)) * window
    PSD = np.abs(np.fft.fft2(x))**2 / np.sum(window**2)
    qy = np.fft.fftfreq(v.shape[0])[:, None] * np.ones((1, v.shape[1]))
    qx = np.fft.fftfreq(v.shape[1])[None, :] * np.ones((v.shape[0], 1))
    q = np.hypot(qx, qy)
    sy, sx = _SigmaYX(sigma_hp)
    q_h = 0.25 / min(sy, sx)
    high_q = q >= q_h
    PSD[high_q] /= (1 - np.exp(-2*np.pi**2*((sy*qy[high_q])**2 + (sx*qx[high_q])**2)))**2
    # radial profile in the fitting range
    dq = 1.0 / min(v.shape)
    sel = high_q & (q <= min(fit_range * q_h, 0.45))
    bins = np.floor(q[sel] / dq).astype(int)
    counts = np.bincount(bins)
    use = counts > 0
    q_prof = np.bincount(bins, weights=q[sel])[use] / counts[use]
    P_prof = np.bincount(bins, weights=PSD[sel])[use] / counts[use]
    if len(q_prof) >= fit_order + 2:
        lowq_fit = np.polyfit(q_prof, P_prof, fit_order, w=np.sqrt(counts[use]))[::-1]
    else:
        logger.warning('ImgFilters: image too small to fit the speckle spectrum at small wavevectors: constant extrapolation used')
        lowq_fit = np.array([np.mean(P_prof) if len(P_prof) > 0 else np.mean(PSD[high_q])])
    if lowq_fit[0] <= 0:
        logger.warning('ImgFilters: negative extrapolated speckle spectrum at q=0: constant extrapolation used')
        lowq_fit = np.array([np.mean(P_prof)])
    PSD[~high_q] = np.polyval(lowq_fit[::-1], q[~high_q])
    return PSD, qy, qx, [float(v) for v in lowq_fit]

def _SpeckleAutocovariance(PSD, max_lag=16):
    """Autocovariance of relative speckle fluctuations (2D, centered, lags up to max_lag), from the output of _SpeckleSpectrum"""
    Corr = np.fft.fftshift(np.real(np.fft.ifft2(PSD)))
    cy, cx = Corr.shape[0] // 2, Corr.shape[1] // 2
    max_lag = int(min(max_lag, cy - 1, cx - 1))
    return Corr[cy-max_lag:cy+max_lag+1, cx-max_lag:cx+max_lag+1]

def _EnvelopeNoiseVariance(PSD, qy, qx, lowq_fit, sigma):
    """Variance of the relative error on the envelope estimated with a Gaussian of width sigma, due to speckle noise

    s2 = integral of PSD(q)*|G(q)|^2, with G the transfer function of the Gaussian filter.
    The polynomial a0 + a1*q + ... is integrated analytically (it dominates), the difference with the measured spectrum numerically.
    For isotropic sigma: integral of q^k |G(q)|^2 d^2q = pi*Gamma(k/2+1)/(4*pi^2*sigma^2)^(k/2+1)

    Parameters
    ----------
    PSD, qy, qx, lowq_fit : output of _SpeckleSpectrum
    sigma : sigma of the Gaussian filter used to estimate the envelope. Scalar, or (sigma_y, sigma_x)
    """
    sy, sx = _SigmaYX(sigma)
    model_integral = np.sum([lowq_fit[k] * np.pi * math.gamma(k/2.0 + 1) / (4*np.pi**2*sy*sx)**(k/2.0 + 1) for k in range(len(lowq_fit))])
    G2 = np.exp(-4*np.pi**2*((sy*qy)**2 + (sx*qx)**2))
    return float(model_integral + np.mean((PSD - np.polyval(lowq_fit[::-1], np.hypot(qx, qy))) * G2))

def _FrameWeights(offsets, avg_sigma=None):
    """Weights (not normalized) of images at given offsets from the current image: 1 if avg_sigma is None, exp(-offset^2/(2*avg_sigma^2)) otherwise"""
    offsets = np.asarray(offsets, dtype=np.float64)
    if avg_sigma is None:
        return np.ones(offsets.shape)
    else:
        return np.exp(-0.5 * (offsets / avg_sigma)**2)

def _AveragingError(avg_halfwidth, avg_sigma, StructFunc, NoiseCorr, NoiseVar):
    """Mean squared (relative) error of the envelope estimated by averaging images i-avg_halfwidth, ..., i+avg_halfwidth

    With l = log(envelope), n = speckle noise on l, F = true envelope, normalized weights w_k (k = image offset, |k| <= avg_halfwidth):
    E = < ( sum_k w_k l_{t+k} - F_t )^2 >
      = sum_{j,k} w_j w_k [ (D(j)+D(k)-D(j-k))/2 + s2*(rho(j)+rho(k)-1) ]
    where D is the measured structure function of l, s2 the variance of n and rho its time correlation
    (StructFunc and NoiseCorr must be defined up to lag 2*avg_halfwidth)
    """
    offs = np.arange(-avg_halfwidth, avg_halfwidth + 1)
    w = _FrameWeights(offs, avg_sigma)
    w /= np.sum(w)
    j = np.abs(offs)[:, None]
    k = np.abs(offs)[None, :]
    jk = np.abs(offs[:, None] - offs[None, :])
    return float(np.dot(w, np.dot(0.5*(StructFunc[j] + StructFunc[k] - StructFunc[jk]) + NoiseVar*(NoiseCorr[j] + NoiseCorr[k] - 1), w)))

def AveragingWindow(img_idx, avg_halfwidth, img_num, avg_sigma=None):
    """Images whose envelopes are averaged to estimate the envelope of image img_idx, and their weights

    The window includes images img_idx-avg_halfwidth, ..., img_idx+avg_halfwidth (both ends included).
    At the beginning and at the end of the stack it is truncated: it always contains img_idx,
    with the largest weight, and it is not centered on img_idx only within avg_halfwidth images from the stack ends

    Parameters
    ----------
    img_idx : index of the image
    avg_halfwidth : half width of the window (non-negative integer). 0: no average
    img_num : total number of images
    avg_sigma : None or positive float. If None, all images in the window have the same weight.
                Otherwise, image img_idx+k has weight exp(-k^2/(2*avg_sigma^2))

    Returns
    -------
    start, end : the window includes images start, start+1, ..., end-1
    weights : 1D array with the weights of images start, ..., end-1, normalized to sum 1
    """
    img_idx, avg_halfwidth = int(img_idx), int(avg_halfwidth)
    start, end = max(img_idx - avg_halfwidth, 0), min(img_idx + avg_halfwidth + 1, int(img_num))
    weights = _FrameWeights(np.arange(start, end) - img_idx, avg_sigma)
    return start, end, weights / np.sum(weights)

def GaussianNormWeights(shape, sigma, mask=None, truncate=4.0):
    """Normalization weights of the masked Gaussian convolution, G_sigma * M

    Parameters
    ----------
    shape : image shape (rows, columns)
    sigma : standard deviation of the Gaussian kernel (px). Scalar, or (sigma_y, sigma_x)
    mask : None or 2D boolean array, True on valid pixels. If None, all pixels are valid
    truncate : truncate the Gaussian kernel at this many standard deviations

    Returns
    -------
    2D float array, in [0,1]: 1 in the bulk of the valid region, smaller close to image edges and to masked pixels
    """
    mask = _ValidateMask(mask, shape)
    if mask is None:
        weights = np.ones(shape, dtype=np.float64)
    else:
        weights = mask.astype(np.float64)
    return ndimage.gaussian_filter(weights, sigma, mode='constant', cval=0.0, truncate=truncate)

def EstimateEnvelope(image, sigma, mask=None, dark=None, norm_weights=None, min_weight=0.05, truncate=4.0):
    """Estimates the low spatial frequency envelope of one image

    L = [G_sigma * (M I)] / [G_sigma * M]

    Parameters
    ----------
    image : 2D array
    sigma : standard deviation of the Gaussian kernel (px). Scalar, or (sigma_y, sigma_x)
            It should be much larger than the speckle size, and much smaller than the envelope wavelength
    mask : None or 2D boolean array, True on valid pixels. If None, all pixels are valid
           Masked pixels are not used to estimate the envelope. Non-finite pixels are always masked
    dark : None, scalar or 2D array. If not None, it is subtracted from the image before filtering
    norm_weights : None or 2D array with the output of GaussianNormWeights(image.shape, sigma, mask, truncate).
                   Pass it to save time when processing many images with the same mask.
                   If None, it is computed
    min_weight : envelope is set to NaN where norm_weights < min_weight
                 (far from any valid pixel: the envelope cannot be estimated)
    truncate : truncate the Gaussian kernel at this many standard deviations

    Returns
    -------
    env : 2D float64 array with the envelope (dark-subtracted, if dark is given)
    """
    img = _PrepareImage(image, dark)
    mask = _ValidateMask(mask, img.shape)
    nonfinite = ~np.isfinite(img)
    if np.any(nonfinite):
        mask = ~nonfinite if mask is None else (mask & ~nonfinite)
        norm_weights = None
    if mask is not None:
        img[~mask] = 0
    if norm_weights is None:
        norm_weights = GaussianNormWeights(img.shape, sigma, mask=mask, truncate=truncate)
    env = ndimage.gaussian_filter(img, sigma, mode='constant', cval=0.0, truncate=truncate)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(norm_weights >= min_weight, env / norm_weights, np.nan)

def RemoveEnvelope(image, envelope, ref_envelope=None, mask=None, dark=None, min_envelope=None):
    """Divides one image by its envelope

    I' = (I - dark) * ref_envelope / envelope + dark

    Parameters
    ----------
    image : 2D array
    envelope : 2D array, envelope of the (dark-subtracted) image, typically from EstimateEnvelope
    ref_envelope : None, scalar or 2D array. If None, the spatial average of envelope is used
                   (the corrected image is flat, with the same average intensity)
    mask : None or 2D boolean array, True on valid pixels. Masked pixels are not modified
    dark : None, scalar or 2D array. Camera offset, subtracted before dividing and added back afterwards
    min_envelope : pixels where envelope <= min_envelope are not modified.
                   If None, it is set to 1e-3 times the average envelope

    Returns
    -------
    res : 2D float64 array with the corrected image.
          Pixels where envelope is not valid (NaN, too small, masked) keep their original value
    """
    res = np.array(image, dtype=np.float64)
    envelope = np.asarray(envelope, dtype=np.float64)
    valid = np.isfinite(envelope)
    mask = _ValidateMask(mask, res.shape)
    if mask is not None:
        valid &= mask
    if not np.any(valid):
        logger.warning('ImgFilters.RemoveEnvelope: no valid envelope pixel. Image returned unchanged')
        return res
    avg_env = np.mean(envelope[valid])
    if ref_envelope is None:
        ref_envelope = avg_env
    if min_envelope is None:
        min_envelope = 1e-3 * np.abs(avg_env)
    with np.errstate(invalid='ignore', divide='ignore'):
        valid &= (envelope > min_envelope)
        corr = _PrepareImage(image, dark) * ref_envelope / envelope
    if dark is not None:
        corr += dark
    valid &= np.isfinite(corr)
    res[valid] = corr[valid]
    return res

def _ReferenceEnvelope(envelope, mode='full', tavg_envelope=None, mask=None):
    """Reference envelope R(t) used to correct an image (see module docstring)"""
    valid = np.isfinite(envelope)
    if mask is not None:
        valid &= mask
    avg_env = np.mean(envelope[valid]) if np.any(valid) else np.nan
    if mode == 'full':
        return avg_env
    elif mode == 'fluct':
        return tavg_envelope * (avg_env / np.mean(tavg_envelope[valid & np.isfinite(tavg_envelope)]))
    else:
        raise ValueError('ImgFilters: mode "{0}" not recognized. Available modes: {1}'.format(mode, _valid_modes))

def _TimeAveragedEnvelope(GetImg, img_num, sigma, mask=None, dark=None, norm_weights=None, min_weight=0.05, truncate=4.0):
    """Envelope of the time-averaged image (it coincides with the time average of single-image envelopes)"""
    avg_img = None
    for img_idx in range(img_num):
        if avg_img is None:
            avg_img = sf.AsFloatIfInteger(GetImg(img_idx)).astype(np.float64)
        else:
            avg_img += GetImg(img_idx)
    avg_img /= img_num
    return EstimateEnvelope(avg_img, sigma, mask=mask, dark=dark, norm_weights=norm_weights, min_weight=min_weight, truncate=truncate)

def _IterEnvelopes(GetImg, img_num, img_shape, sigma, avg_halfwidth=0, avg_sigma=None, mask=None, dark=None, min_weight=0.05, truncate=4.0):
    """Generator processing images one after the other, and yielding (img_idx, raw_image, envelope)

    Envelopes of single images are normalized by their spatial average, averaged on the
    window of the current image (see AveragingWindow), then multiplied by the spatial
    average of the envelope of the current image: global intensity fluctuations are not averaged out.
    The images of the current window are kept in a buffer: each image is read only once.
    """
    norm_weights = GaussianNormWeights(img_shape, sigma, mask=mask, truncate=truncate)
    buffer = collections.OrderedDict()  # img_idx -> [raw image, normalized envelope, average envelope]
    env_sum = np.zeros(img_shape, dtype=np.float64)  # sum of normalized envelopes in the window (constant weights)
    for img_idx in range(img_num):
        start, end, weights = AveragingWindow(img_idx, avg_halfwidth, img_num, avg_sigma)
        for add_idx in range(start, end):
            if add_idx not in buffer:
                raw = GetImg(add_idx)
                env = EstimateEnvelope(raw, sigma, mask=mask, dark=dark, norm_weights=norm_weights, min_weight=min_weight, truncate=truncate)
                valid = np.isfinite(env) if mask is None else (np.isfinite(env) & mask)
                avg_env = np.mean(env[valid]) if np.any(valid) else np.nan
                norm_env = (env / avg_env).astype(np.float32)
                buffer[add_idx] = [raw, norm_env, avg_env]
                env_sum += norm_env
        for old_idx in list(buffer.keys()):
            if old_idx < start:
                env_sum -= buffer[old_idx][1]
                del buffer[old_idx]
        raw, norm_env, avg_env = buffer[img_idx]
        if end - start == 1:
            yield img_idx, raw, avg_env * norm_env.astype(np.float64)
        elif avg_sigma is None:
            yield img_idx, raw, avg_env * env_sum / (end - start)
        else:
            avg_norm_env = np.zeros(img_shape, dtype=np.float64)
            for cur_idx, cur_weight in zip(range(start, end), weights):
                avg_norm_env += cur_weight * buffer[cur_idx][1]
            yield img_idx, raw, avg_env * avg_norm_env

def _IsAuto(param):
    return isinstance(param, str) and param.lower() == 'auto'

def _CheckAvgHalfwidth(avg_halfwidth):
    """Validates avg_halfwidth (non-negative integer)"""
    try:
        valid = (not isinstance(avg_halfwidth, str)) and int(avg_halfwidth) == avg_halfwidth and avg_halfwidth >= 0
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError('ImgFilters: avg_halfwidth should be a non-negative integer or "auto" ("{0}" given)'.format(avg_halfwidth))
    return int(avg_halfwidth)

def _CheckAvgSigma(avg_sigma):
    """Validates avg_sigma (None or positive float)"""
    if avg_sigma is None:
        return None
    if isinstance(avg_sigma, str) or not avg_sigma > 0:
        raise ValueError('ImgFilters: avg_sigma should be None, a positive number or "auto" ("{0}" given)'.format(avg_sigma))
    return float(avg_sigma)

def _ValidateAveraging(avg_halfwidth, avg_sigma, ImgSource, img_num, sigma, mask=None, dark=None, min_weight=0.05, truncate=4.0, calib_params=None):
    """Returns (avg_halfwidth, avg_sigma). If any of them is 'auto', EstimateAveragingWindow is called"""
    if _IsAuto(avg_halfwidth) or _IsAuto(avg_sigma):
        calib_params = {} if calib_params is None else dict(calib_params)
        calib_params['return_details'] = False
        avg_halfwidth, avg_sigma = EstimateAveragingWindow(ImgSource, sigma, avg_halfwidth=avg_halfwidth, avg_sigma=avg_sigma, mask=mask, dark=dark,
                                                           min_weight=min_weight, truncate=truncate, **calib_params)
    avg_halfwidth = _CheckAvgHalfwidth(avg_halfwidth)
    avg_sigma = _CheckAvgSigma(avg_sigma)
    if avg_halfwidth >= img_num:
        logger.warning('ImgFilters: avg_halfwidth ({0}) not smaller than the number of images ({1}): reduced to {2}'.format(avg_halfwidth, img_num, img_num-1))
        avg_halfwidth = img_num - 1
    return avg_halfwidth, avg_sigma

def EstimateAveragingWindow(ImgSource, sigma, avg_halfwidth='auto', avg_sigma=None, max_halfwidth=15, calib_zRange=None, mask=None, dark=None,
                            tolerance=0.05, min_weight=0.05, truncate=4.0, max_px=200000, return_details=False):
    """Estimates the optimal window (half width N and weights) on which to average envelopes

    Averaging the envelope of image i with those of images i-N, ..., i+N (see AveragingWindow) reduces
    the speckle noise of the estimate, as long as speckles decorrelate within the window, but it biases
    the estimate if the envelope evolves within the window. This function computes the mean squared relative
    error of the envelope, E(N, avg_sigma), and returns the smallest N such that
        min_{avg_sigma} E(N, avg_sigma) <= min(E) + tolerance * E(0)
    together with the avg_sigma minimizing E(N, avg_sigma). E(0) is the error of single-image envelopes.
    E is computed from quantities measured on a calibration chunk of images (see _AveragingError):
    - D(tau): structure function of the log-envelope. It contains both the envelope evolution and the speckle noise
    - s2: variance of the speckle noise on the log-envelope of one image, computed from the speckle autocovariance
    - rho(tau): time correlation of the speckle noise, measured on speckles band-passed at length scales ~sigma

    Notes
    -----
    - If speckles do not decorrelate within the window (slow dynamics), averaging does not reduce the noise
      (rho~1): N=0 is returned
    - The returned window optimizes the accuracy of the envelope, not of correlation functions computed on corrected images.
      With N=0, the speckle noise of the envelope comes from the corrected image itself: it reduces the speckle
      contrast by a constant factor ~(1-3*s2/beta), which cancels out after d0 normalization (for homogeneous dynamics).
      With N>0, the envelope of image i contains the speckles of image i+k with weight w(k) (normalized weights),
      and envelopes of images i and i+k share part of their speckle noise. For speckles decorrelating faster than
      the window, d0-normalized correlations get an offset
          ~ s2/beta * [ sum_j w(j)*w(j+k) - 4*w(k) ]
      at lag k: negative for |k| <= N (~ -3*s2/((2N+1)*beta) for constant weights), slightly positive for N < |k| <= 2N.
      On synthetic data with independent speckles, measured offsets agree with this formula within ~20% (with sigma ~5 speckle
      sizes, s2~3.5e-3: ~-4e-3 at lag 1 for N=1, ~-0.6e-3 for N=10); they are larger when speckles decorrelate over a few images.
      Gaussian weights concentrate the offset at short lags, but they do not remove it.
      For correlation analysis avg_halfwidth=0 is therefore recommended; averaging is useful when the envelope itself
      is of interest (e.g. to study the dynamics of the fringes)

    Parameters
    ----------
    ImgSource : 3D array (img_num, rows, columns), or MIfile/MIstack object
    sigma : standard deviation of the Gaussian kernel used to estimate envelopes (px). Scalar, or (sigma_y, sigma_x)
    avg_halfwidth : 'auto' or non-negative integer. If 'auto', the optimal half width is searched between 0 and max_halfwidth.
                    Otherwise, the half width is fixed (use it to calibrate avg_sigma only)
    avg_sigma : None, positive float or 'auto'. Standard deviation (in images) of the Gaussian weights (see AveragingWindow).
                None: constant weights. 'auto': the optimal value is searched (constant weights are also tested)
    max_halfwidth : maximum half width to be tested (used if avg_halfwidth=='auto')
    calib_zRange : range of images [start, end] used for the calibration.
                   It should contain at least 2*(2*max_halfwidth+1) images (otherwise max_halfwidth is reduced)
                   If None, the first min(img_num, 3*(2*max_halfwidth+1)) images are used
    mask : None or 2D boolean array, True on valid pixels
    dark : None, scalar or 2D array. Camera offset, subtracted before estimating envelopes
    tolerance : accept a smaller window if its error exceeds the minimum by less than tolerance*E(0)
                Set it to 0 to get the window with minimum error
    min_weight : see EstimateEnvelope
    truncate : truncate the Gaussian kernel at this many standard deviations
    max_px : maximum number of pixels per image used to compute D(tau) and rho(tau)
    return_details : if True, also return a dictionary with the calibration data

    Returns
    -------
    avg_halfwidth : int, optimal half width
    avg_sigma : None or float, optimal standard deviation of the Gaussian weights (None: constant weights)
    details : (only if return_details) dictionary with keys:
              'halfwidths' : 1D array of N values tested
              'avg_sigmas' : 1D array of avg_sigma values tested (np.inf stands for constant weights)
              'error' : 2D array E(N, avg_sigma), mean squared relative error of the envelope
              'lags' : time lags (in image units) on which D and rho are computed
              'struct_func' : D(lag)
              'noise_corr' : rho(lag)
              'noise_var' : s2
              'calib_zRange' : range of images used
    """
    GetImg, img_num, img_shape = _ImageSource(ImgSource)
    mask = _ValidateMask(mask, img_shape)
    auto_halfwidth, auto_sigma = _IsAuto(avg_halfwidth), _IsAuto(avg_sigma)
    if auto_halfwidth:
        max_halfwidth = int(max_halfwidth)
    else:
        max_halfwidth = _CheckAvgHalfwidth(avg_halfwidth)
    if not auto_sigma:
        avg_sigma = _CheckAvgSigma(avg_sigma)
    if calib_zRange is None:
        calib_zRange = [0, min(img_num, 3*(2*max_halfwidth+1))]
    calib_zRange = sf.ValidateRange(list(calib_zRange), img_num, MinVal=0)
    if calib_zRange[2] != 1:
        logger.warning('ImgFilters.EstimateAveragingWindow: step of calib_zRange ({0}) ignored: consecutive images are needed'.format(calib_zRange[2]))
    idx_list = list(range(int(calib_zRange[0]), min(int(calib_zRange[1]), img_num)))
    num_cal = len(idx_list)
    # lags up to 2*max_halfwidth are needed, each one averaged on at least half of the calibration images
    max_allowed = max(0, (num_cal // 2 - 1) // 2)
    if max_halfwidth > max_allowed:
        logger.warning('ImgFilters.EstimateAveragingWindow: calibration range contains {0} images, half width reduced from {1} to {2}'.format(num_cal, max_halfwidth, max_allowed))
        max_halfwidth = max_allowed
    if max_halfwidth < 1:
        if auto_halfwidth or avg_halfwidth > 0:
            logger.warning('ImgFilters.EstimateAveragingWindow: not enough images for the calibration. avg_halfwidth=0 returned')
        res = (0, None if auto_sigma else avg_sigma)
        if return_details:
            return res + ({'halfwidths':np.array([0]), 'avg_sigmas':np.array([np.inf]), 'error':np.array([[np.nan]]), 'lags':np.array([0]),
                           'struct_func':np.array([0.0]), 'noise_corr':np.array([1.0]), 'noise_var':np.nan, 'calib_zRange':calib_zRange},)
        return res

    # Statistics are computed on pixels far enough from image edges and masked pixels
    norm_weights = GaussianNormWeights(img_shape, sigma, mask=mask, truncate=truncate)
    stat_mask = norm_weights >= 0.99 * np.max(norm_weights)
    if mask is not None:
        stat_mask &= mask
    if np.count_nonzero(stat_mask) < 100:
        logger.warning('ImgFilters.EstimateAveragingWindow: few pixels far from edges and masked regions: statistics extended to pixels closer to edges')
        stat_mask = norm_weights >= 0.5 * np.max(norm_weights)
        if mask is not None:
            stat_mask &= mask
    # Envelopes are smooth: they are sampled on a sparse grid, with spacing ~sigma/2 (~sigma/4 for band-passed speckles)
    sel_px = []
    for sub in [max(1, int(_MinSigma(sigma)/2)), max(1, int(_MinSigma(sigma)/4))]:
        grid = np.zeros(img_shape, dtype=bool)
        grid[::sub, ::sub] = True
        cur_sel = np.flatnonzero(stat_mask & grid)
        if len(cur_sel) > max_px:
            cur_sel = cur_sel[::int(np.ceil(len(cur_sel) / max_px))]
        sel_px.append(cur_sel)
    logger.debug('ImgFilters.EstimateAveragingWindow: calibration on {0} images ({1}), max_halfwidth={2}, {3} pixels for envelopes, {4} for band-passed speckles'.format(num_cal, calib_zRange, max_halfwidth, len(sel_px[0]), len(sel_px[1])))

    log_env = np.empty((num_cal, len(sel_px[0])), dtype=np.float32)
    band = np.empty((num_cal, len(sel_px[1])), dtype=np.float32)
    noise_var_list = []
    for i, img_idx in enumerate(idx_list):
        img = _PrepareImage(GetImg(img_idx), dark)
        env = EstimateEnvelope(img, sigma, mask=mask, norm_weights=norm_weights, min_weight=min_weight, truncate=truncate)
        with np.errstate(invalid='ignore', divide='ignore'):
            good = stat_mask & (env > 0)
            cur_log = np.log(np.where(good, env, np.nan)).ravel()[sel_px[0]]
            hp_img = np.where(good, img / env - 1.0, 0.0)
        log_env[i] = cur_log - np.nanmean(cur_log)
        band[i] = ndimage.gaussian_filter(hp_img, 0.5*np.asarray(sigma, dtype=float), mode='constant', cval=0.0, truncate=truncate).ravel()[sel_px[1]]
        if i < 5:
            PSD, qy, qx, lowq_fit = _SpeckleSpectrum(hp_img, good, sigma)
            noise_var_list.append(_EnvelopeNoiseVariance(PSD, qy, qx, lowq_fit, sigma))
    noise_var = float(np.mean(noise_var_list))

    lags = np.arange(2*max_halfwidth+1)
    struct_func = np.zeros(len(lags))
    noise_corr = np.ones(len(lags))
    band_var = np.mean(np.square(band, dtype=np.float64))
    for tau in lags[1:]:
        struct_func[tau] = np.nanmean(np.square(log_env[tau:] - log_env[:-tau], dtype=np.float64))
        noise_corr[tau] = np.mean(np.multiply(band[tau:], band[:-tau], dtype=np.float64)) / band_var

    halfwidths = np.arange(max_halfwidth+1) if auto_halfwidth else np.array([max_halfwidth])
    if auto_sigma:
        sigma_list = [float(s) for s in np.geomspace(0.3, 2.0*max_halfwidth, 25)] + [None]
    else:
        sigma_list = [avg_sigma]
    error = np.array([[_AveragingError(n, s, struct_func, noise_corr, noise_var) for s in sigma_list] for n in halfwidths])
    best_error = np.min(error, axis=1)
    sel = int(np.nonzero(best_error <= np.min(best_error) + tolerance*noise_var)[0][0])
    avg_halfwidth = int(halfwidths[sel])
    avg_sigma = sigma_list[int(np.argmin(error[sel]))]
    if avg_halfwidth == 0 and auto_sigma:
        avg_sigma = None
    logger.info('ImgFilters.EstimateAveragingWindow: single-image envelope noise {0:.2e} (rms), noise correlation at lag 1: {1:.3f}, '
                 'structure function at lag 1: {2:.2e}. Optimal window: avg_halfwidth={3}, {4} weights (envelope error reduced by a factor {5:.2f})'.format(
                     np.sqrt(noise_var), noise_corr[1], struct_func[1], avg_halfwidth,
                     'constant' if avg_sigma is None else 'Gaussian (avg_sigma={0:.2f})'.format(avg_sigma), noise_var/best_error[sel]))
    if return_details:
        return avg_halfwidth, avg_sigma, {'halfwidths':halfwidths, 'avg_sigmas':np.array([np.inf if s is None else s for s in sigma_list]),
                                          'error':error, 'lags':lags, 'struct_func':struct_func,
                                          'noise_corr':noise_corr, 'noise_var':noise_var, 'calib_zRange':calib_zRange}
    else:
        return avg_halfwidth, avg_sigma

def EnvelopeDiagnostics(image, sigma=None, mask=None, dark=None, block_size=None, truncate=4.0, max_lag=16):
    """Speckle and envelope statistics of one image, to check whether envelope correction is needed and to choose sigma

    It computes:
    - speckle statistics (contrast, size, area), from the power spectrum of the image divided by its envelope
      estimated with sigma (corrected for the high-pass filter, see _SpeckleSpectrum)
    - a test of the multiplicative hypothesis: the image is divided in blocks, and the standard
      deviation of each block is fitted as a linear function of its mean. If the envelope multiplies
      the speckle pattern, std is proportional to the mean (intercept ~0, high correlation).
      An additive background B gives std = slope*(mean - B): B is reported as 'additive_offset'
    - the relative rms amplitude of the envelope (corrected for the speckle noise)
      and its dominant wavelength, from the peak of its power spectrum
    - a suggested sigma (dominant wavelength / 15)

    Parameters
    ----------
    image : 2D array
    sigma : sigma used to separate speckles from the envelope. If None, max(4, min(image.shape)/25) is used
    mask : None or 2D boolean array, True on valid pixels
    dark : None, scalar or 2D array. Camera offset, subtracted before the analysis
    block_size : size (px) of the blocks used to test the multiplicative hypothesis. Blocks should be much smaller than the
                 envelope wavelength. If None, max(8, min(10*speckle_size, envelope_wavelength/8)) is used
    truncate : truncate the Gaussian kernel at this many standard deviations
    max_lag : maximum lag (px) of the speckle autocorrelation used to compute the speckle size

    Returns
    -------
    res : dictionary with keys:
          'sigma_hp' : sigma used to separate speckles from the envelope
          'contrast' : variance of the relative speckle fluctuations (beta), including camera noise
          'speckle_size' : full width at half maximum of the speckle autocorrelation (px)
          'speckle_area' : integral of the normalized speckle autocorrelation (px^2), including diffraction rings
          'block_size', 'block_mean', 'block_std' : block statistics
          'slope', 'intercept', 'corr_coeff' : linear fit block_std = slope*block_mean + intercept, and correlation coefficient
          'additive_offset' : -intercept/slope, estimated additive background (same units as image)
          'local_contrast' : 10th, 50th and 90th percentiles of block_std/block_mean
          'envelope_map' : relative envelope (normalized to average 1), estimated with a small sigma (~1.5 speckle sizes)
          'envelope_rms' : relative rms amplitude of the envelope, corrected for speckle noise
          'envelope_noise_rms' : relative rms speckle noise on envelope_map
          'envelope_wavelength' : dominant wavelength of the envelope (px), restricted to wavelengths > 10 speckle sizes
          'envelope_angle' : direction of the dominant envelope wavevector (degrees, 0 = along x)
          'suggested_sigma' : envelope_wavelength / 15
    """
    img = _PrepareImage(image, dark)
    mask = _ValidateMask(mask, img.shape)
    res = {}

    # Speckle statistics on relative speckle fluctuations h = I/L - 1
    sigma_hp = max(4.0, min(img.shape)/25.0) if sigma is None else sigma
    res['sigma_hp'] = sigma_hp
    norm_weights = GaussianNormWeights(img.shape, sigma_hp, mask=mask, truncate=truncate)
    env = EstimateEnvelope(img, sigma_hp, mask=mask, norm_weights=norm_weights, truncate=truncate)
    valid = norm_weights >= 0.99 * np.max(norm_weights)
    if mask is not None:
        valid &= mask
    with np.errstate(invalid='ignore', divide='ignore'):
        valid &= (env > 0)
        hp_img = np.where(valid, img / env - 1.0, 0.0)
    PSD, psd_qy, psd_qx, lowq_fit = _SpeckleSpectrum(hp_img, valid, sigma_hp)
    Corr = _SpeckleAutocovariance(PSD, max_lag=max_lag)
    c = Corr.shape[0] // 2
    res['contrast'] = float(Corr[c, c])
    corr_prof = _AxisProfile(Corr) / res['contrast']
    half_idx = _FirstBelow(corr_prof, 0.5)
    if half_idx > 0:
        half_width = half_idx - 1 + (corr_prof[half_idx-1] - 0.5) / (corr_prof[half_idx-1] - corr_prof[half_idx])
    else:
        half_width = 0.5
    res['speckle_size'] = float(2 * half_width)
    res['speckle_area'] = float(lowq_fit[0] / res['contrast'])

    # Envelope amplitude and wavelength, with a small sigma
    sigma_env = max(2.0, 1.5 * res['speckle_size'])
    norm_weights_env = GaussianNormWeights(img.shape, sigma_env, mask=mask, truncate=truncate)
    env = EstimateEnvelope(img, sigma_env, mask=mask, norm_weights=norm_weights_env, truncate=truncate)
    valid_env = norm_weights_env >= 0.99 * np.max(norm_weights_env)
    if mask is not None:
        valid_env &= mask
    with np.errstate(invalid='ignore'):
        valid_env &= (env > 0)
    rel_env = env / np.mean(env[valid_env])
    res['envelope_map'] = rel_env
    noise_var = _EnvelopeNoiseVariance(PSD, psd_qy, psd_qx, lowq_fit, sigma_env)
    res['envelope_noise_rms'] = float(np.sqrt(max(noise_var, 0)))
    res['envelope_rms'] = float(np.sqrt(max(np.var(rel_env[valid_env]) - noise_var, 0)))
    window = np.outer(np.hanning(img.shape[0]), np.hanning(img.shape[1]))
    spectrum = np.abs(np.fft.fft2(np.where(valid_env, rel_env - 1.0, 0.0) * window))**2
    qy = np.fft.fftfreq(img.shape[0])[:, None] * np.ones((1, img.shape[1]))
    qx = np.fft.fftfreq(img.shape[1])[None, :] * np.ones((img.shape[0], 1))
    q = np.hypot(qx, qy)
    iy, ix = np.indices(img.shape)
    iy = np.minimum(iy, img.shape[0] - iy)
    ix = np.minimum(ix, img.shape[1] - ix)
    spectrum[(iy**2 + ix**2 < 2.25) | (q > 0.1 / max(res['speckle_size'], 1.0))] = 0
    peak = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    res['envelope_wavelength'] = float(1.0 / q[peak])
    res['envelope_angle'] = float(np.degrees(np.arctan2(qy[peak], qx[peak])))
    res['suggested_sigma'] = res['envelope_wavelength'] / 15.0
    if res['suggested_sigma'] < 2 * res['speckle_size']:
        logger.warning('ImgFilters.EnvelopeDiagnostics: suggested sigma ({0:.1f} px) is smaller than 2 speckle sizes ({1:.1f} px): '
                        'envelope and speckles are not well separated'.format(res['suggested_sigma'], 2*res['speckle_size']))

    # Multiplicative hypothesis: block std vs block mean
    if block_size is None:
        block_size = int(max(8, min(np.ceil(10 * res['speckle_size']), res['envelope_wavelength'] / 8)))
    res['block_size'] = block_size
    ny, nx = img.shape[0] // block_size, img.shape[1] // block_size
    blocks = img[:ny*block_size, :nx*block_size].reshape(ny, block_size, nx, block_size).transpose(0, 2, 1, 3).reshape(ny*nx, -1)
    if mask is None:
        use_blocks = np.ones(ny*nx, dtype=bool)
    else:
        use_blocks = mask[:ny*block_size, :nx*block_size].reshape(ny, block_size, nx, block_size).transpose(0, 2, 1, 3).reshape(ny*nx, -1).all(axis=1)
    res['block_mean'] = np.mean(blocks[use_blocks], axis=1)
    res['block_std'] = np.std(blocks[use_blocks], axis=1)
    if np.count_nonzero(use_blocks) >= 3:
        res['slope'], res['intercept'] = [float(v) for v in np.polyfit(res['block_mean'], res['block_std'], 1)]
        res['corr_coeff'] = float(np.corrcoef(res['block_mean'], res['block_std'])[0, 1])
        res['additive_offset'] = -res['intercept'] / res['slope'] if res['slope'] > 0 else np.nan
        res['local_contrast'] = np.percentile(res['block_std'] / res['block_mean'], [10, 50, 90])
    else:
        logger.warning('ImgFilters.EnvelopeDiagnostics: less than 3 valid blocks of {0}x{0} px: multiplicative test skipped'.format(block_size))
        res['slope'], res['intercept'], res['corr_coeff'], res['additive_offset'] = np.nan, np.nan, np.nan, np.nan
        res['local_contrast'] = np.full(3, np.nan)
    logger.info('ImgFilters.EnvelopeDiagnostics: contrast {0:.3f}, speckle size {1:.2f} px; std = {2:.3f}*mean + {3:.3g} (correlation {4:.3f}); '
                 'envelope rms {5:.3f}, wavelength {6:.1f} px; suggested sigma {7:.1f} px'.format(res['contrast'], res['speckle_size'],
                 res['slope'], res['intercept'], res['corr_coeff'], res['envelope_rms'], res['envelope_wavelength'], res['suggested_sigma']))
    return res

def RemoveEnvelopeStack(ImgStack, sigma, avg_halfwidth=0, avg_sigma=None, mode='full', mask=None, dark=None, min_weight=0.05, truncate=4.0,
                        calib_params=None, return_envelope=False):
    """Divides all images of a stack by their envelope. The result is kept in memory

    Parameters
    ----------
    ImgStack : 3D array (img_num, rows, columns), or MIfile/MIstack object
    sigma : standard deviation of the Gaussian kernel used to estimate envelopes (px). Scalar, or (sigma_y, sigma_x)
    avg_halfwidth : int or 'auto'. The envelope of image i is averaged with those of images i-avg_halfwidth, ..., i+avg_halfwidth
                    (see AveragingWindow). If 0 (recommended for correlation analysis), no average is done.
                    If 'auto', it is estimated by EstimateAveragingWindow (best envelope accuracy)
    avg_sigma : None, float or 'auto'. Weights of the average: constant if None, Gaussian with standard deviation avg_sigma
                (in images) otherwise. If 'auto', it is estimated by EstimateAveragingWindow. Not used if avg_halfwidth=0
    mode : {'full', 'fluct'}. 'full': divide by the envelope (flat corrected images);
           'fluct': only remove temporal fluctuations of the envelope (see module docstring)
    mask : None or 2D boolean array, True on valid pixels. Masked pixels are not used, nor modified
    dark : None, scalar or 2D array. Camera offset, subtracted before the correction and added back afterwards
    min_weight : see EstimateEnvelope
    truncate : truncate the Gaussian kernel at this many standard deviations
    calib_params : None or dict with additional parameters for EstimateAveragingWindow (used if avg_halfwidth or avg_sigma is 'auto')
    return_envelope : if True, also return envelopes

    Returns
    -------
    res : 3D float64 array with corrected images
    env : (only if return_envelope) 3D float32 array with the envelopes used for the correction (dark-subtracted)
    """
    if mode not in _valid_modes:
        raise ValueError('ImgFilters.RemoveEnvelopeStack: mode "{0}" not recognized. Available modes: {1}'.format(mode, _valid_modes))
    GetImg, img_num, img_shape = _ImageSource(ImgStack)
    mask = _ValidateMask(mask, img_shape)
    avg_halfwidth, avg_sigma = _ValidateAveraging(avg_halfwidth, avg_sigma, ImgStack, img_num, sigma, mask=mask, dark=dark,
                                                  min_weight=min_weight, truncate=truncate, calib_params=calib_params)
    tavg_env = None
    if mode == 'fluct':
        tavg_env = _TimeAveragedEnvelope(GetImg, img_num, sigma, mask=mask, dark=dark, min_weight=min_weight, truncate=truncate)
    res = np.empty((img_num,) + img_shape, dtype=np.float64)
    if return_envelope:
        env_res = np.empty((img_num,) + img_shape, dtype=np.float32)
    for img_idx, raw, env in _IterEnvelopes(GetImg, img_num, img_shape, sigma, avg_halfwidth=avg_halfwidth, avg_sigma=avg_sigma,
                                            mask=mask, dark=dark, min_weight=min_weight, truncate=truncate):
        res[img_idx] = RemoveEnvelope(raw, env, ref_envelope=_ReferenceEnvelope(env, mode, tavg_env, mask), mask=mask, dark=dark)
        if return_envelope:
            env_res[img_idx] = env
    if return_envelope:
        return res, env_res
    else:
        return res

def RemoveEnvelopeMI(MIin, out_filename, sigma, avg_halfwidth=0, avg_sigma=None, mode='full', mask=None, dark=None, metadata_filename=None,
                     px_format=None, save_envelope=False, envelope_filename=None, envelope_bin=1,
                     min_weight=0.05, truncate=4.0, calib_params=None, log_every=100):
    """Divides all images of a MIfile by their envelope, and saves the result to a new MIfile

    Images are processed one after the other: memory usage is limited to 2*avg_halfwidth+1 images.
    Metadata of the output MIfile are those of the input MIfile, plus an 'EnvelopeCorrection' section
    with the correction parameters.

    Parameters
    ----------
    MIin : input MIfile (or MIstack) object
    out_filename : filename of the corrected MIfile. It must be different from the input filename
    sigma : standard deviation of the Gaussian kernel used to estimate envelopes (px). Scalar, or (sigma_y, sigma_x)
    avg_halfwidth : int or 'auto'. The envelope of image i is averaged with those of images i-avg_halfwidth, ..., i+avg_halfwidth
                    (see AveragingWindow). If 0 (recommended for correlation analysis), no average is done.
                    If 'auto', it is estimated by EstimateAveragingWindow (best envelope accuracy)
    avg_sigma : None, float or 'auto'. Weights of the average: constant if None, Gaussian with standard deviation avg_sigma
                (in images) otherwise. If 'auto', it is estimated by EstimateAveragingWindow. Not used if avg_halfwidth=0
    mode : {'full', 'fluct'}. 'full': divide by the envelope (flat corrected images);
           'fluct': only remove temporal fluctuations of the envelope (see module docstring). It requires
           an additional reading of the input MIfile, to compute the time-averaged envelope
    mask : None or 2D boolean array, True on valid pixels. Masked pixels are not used, nor modified
    dark : None, scalar or 2D array. Camera offset, subtracted before the correction and added back afterwards
    metadata_filename : filename of the exported metadata. If None, it is generated from out_filename
                        by removing the extension and adding _metadata.ini
    px_format : pixel format of the corrected MIfile. If None, the format of the input MIfile is used.
                For integer formats, corrected values are rounded, and values out of range are clipped
                (the number of clipped pixels is logged and saved in the metadata)
    save_envelope : if True, save envelopes to a float32 MIfile
    envelope_filename : filename of the envelope MIfile. If None, it is generated from out_filename by adding
                        the suffix _envelope. Its metadata are saved in the same folder, with suffix _metadata.ini
    envelope_bin : save envelopes coarse-grained on envelope_bin x envelope_bin pixels (see MIfile.CoarseGrainFrame)
                   Envelopes are smooth: envelope_bin ~ sigma/2 saves disk space without losing information
    min_weight : see EstimateEnvelope
    truncate : truncate the Gaussian kernel at this many standard deviations
    calib_params : None or dict with additional parameters for EstimateAveragingWindow (used if avg_halfwidth or avg_sigma is 'auto')
    log_every : log progress every log_every images. If 0, progress is not logged

    Returns
    -------
    out_mi : MIfile object with corrected images (not opened)
    env_mi : (only if save_envelope) MIfile object with envelopes (not opened)
    """
    if mode not in _valid_modes:
        raise ValueError('ImgFilters.RemoveEnvelopeMI: mode "{0}" not recognized. Available modes: {1}'.format(mode, _valid_modes))
    in_filename = MIin.GetFilename()
    in_list = in_filename if isinstance(in_filename, list) else [in_filename]
    assert os.path.abspath(out_filename) not in [os.path.abspath(f) for f in in_list], 'Output filename should be different from the input one(s): {0}'.format(in_filename)
    GetImg, img_num, img_shape = _ImageSource(MIin)
    mask = _ValidateMask(mask, img_shape)
    avg_input = [avg_halfwidth, avg_sigma]
    avg_halfwidth, avg_sigma = _ValidateAveraging(avg_halfwidth, avg_sigma, MIin, img_num, sigma, mask=mask, dark=dark,
                                                  min_weight=min_weight, truncate=truncate, calib_params=calib_params)
    if px_format is None:
        px_format = MIin.DataFormat()
    out_dtype = MI._data_types[px_format]
    if metadata_filename is None:
        metadata_filename = os.path.splitext(out_filename)[0] + '_metadata.ini'
    if save_envelope:
        envelope_bin = int(envelope_bin)
        if envelope_filename is None:
            envelope_filename = str(sf.AddSuffixToPath(out_filename, '_envelope'))
        env_metadata_filename = os.path.splitext(envelope_filename)[0] + '_metadata.ini'
    for fname in [out_filename, metadata_filename] + ([envelope_filename, env_metadata_filename] if save_envelope else []):
        out_dir = os.path.dirname(fname)
        if len(out_dir) > 0:
            os.makedirs(out_dir, exist_ok=True)

    # Metadata
    out_config = cf.Config()
    if isinstance(getattr(MIin, 'MetaData', None), cf.Config) and MIin.MetaData.HasSection('MIfile'):
        out_config.Update(MIin.MetaData, section='MIfile')
    out_config.Update({'hdr_len': 0, 'gap_bytes': 0, 'endian': '<' if sys.byteorder == 'little' else '>',
                       'shape': [img_num, img_shape[0], img_shape[1]],
                       'px_format': px_format,
                       'fps': MIin.GetFPS(),
                       'px_size': MIin.GetPixelSize()}, section='MIfile')
    if out_config.HasOption('MIfile', 'filename'):
        out_config.Set('MIfile', 'filename', out_filename)
    corr_params = {'source_file': in_filename, 'sigma': sigma, 'avg_halfwidth': avg_halfwidth, 'avg_sigma': avg_sigma,
                   'avg_halfwidth_input': avg_input[0], 'avg_sigma_input': avg_input[1], 'mode': mode, 'min_weight': min_weight, 'truncate': truncate,
                   'dark': 'None' if dark is None else (float(dark) if np.isscalar(dark) else 'array (average {0})'.format(np.mean(dark))),
                   'mask': 'None' if mask is None else 'array ({0} masked pixels)'.format(np.count_nonzero(~mask))}
    if save_envelope:
        corr_params['envelope_file'] = envelope_filename
        corr_params['envelope_bin'] = envelope_bin
    out_mi = MI.MIfile(out_filename, out_config.ToDict(section='MIfile'))
    if save_envelope:
        env_shape = [img_num, img_shape[0]//envelope_bin, img_shape[1]//envelope_bin]
        env_config = cf.Config()
        env_config.Update(out_config, section='MIfile')
        env_config.Update({'shape': env_shape, 'px_format': 'f', 'px_size': MIin.GetPixelSize()*envelope_bin}, section='MIfile')
        if env_config.HasOption('MIfile', 'filename'):
            env_config.Set('MIfile', 'filename', envelope_filename)
        env_mi = MI.MIfile(envelope_filename, env_config.ToDict(section='MIfile'))

    logger.info('ImgFilters.RemoveEnvelopeMI: correcting {0} images of {1} (sigma={2}, avg_halfwidth={3}, avg_sigma={4}, mode={5}). Output: {6}'.format(
                 img_num, in_filename, sigma, avg_halfwidth, avg_sigma, mode, out_filename))
    tavg_env = None
    if mode == 'fluct':
        tavg_env = _TimeAveragedEnvelope(GetImg, img_num, sigma, mask=mask, dark=dark, min_weight=min_weight, truncate=truncate)
    num_clipped = [0, 0]
    if np.dtype(out_dtype).kind in 'iu':
        dtype_range = [np.iinfo(out_dtype).min, np.iinfo(out_dtype).max]
    else:
        dtype_range = None
    for img_idx, raw, env in _IterEnvelopes(GetImg, img_num, img_shape, sigma, avg_halfwidth=avg_halfwidth, avg_sigma=avg_sigma,
                                            mask=mask, dark=dark, min_weight=min_weight, truncate=truncate):
        corr = RemoveEnvelope(raw, env, ref_envelope=_ReferenceEnvelope(env, mode, tavg_env, mask), mask=mask, dark=dark)
        if dtype_range is not None:
            corr = np.rint(corr)
            num_clipped[0] += np.count_nonzero(corr < dtype_range[0])
            num_clipped[1] += np.count_nonzero(corr > dtype_range[1])
            corr = np.clip(corr, dtype_range[0], dtype_range[1])
        out_mi.WriteData(corr.astype(out_dtype), closeAfter=False)
        if save_envelope:
            if envelope_bin > 1:
                env = MI.CoarseGrainFrame(env, envelope_bin)
            env_mi.WriteData(env.astype(np.float32), closeAfter=False)
        if log_every > 0 and (img_idx+1) % log_every == 0:
            logger.info('ImgFilters.RemoveEnvelopeMI: {0}/{1} images processed'.format(img_idx+1, img_num))
    out_mi.Close()
    if save_envelope:
        env_mi.Close()

    if num_clipped[0] + num_clipped[1] > 0:
        logger.warning('ImgFilters.RemoveEnvelopeMI: {0} corrected pixel values below {1} and {2} above {3} were clipped '
                        '({4:.2e} of all pixels). Consider a pixel format with a larger range'.format(num_clipped[0], dtype_range[0],
                        num_clipped[1], dtype_range[1], (num_clipped[0] + num_clipped[1]) / (float(img_num) * np.prod(img_shape))))
    corr_params['clipped_low'] = num_clipped[0]
    corr_params['clipped_high'] = num_clipped[1]
    out_config.AddSection('EnvelopeCorrection', corr_params)
    out_config.Export(metadata_filename)
    out_mi = MI.MIfile(out_filename, metadata_filename)
    if save_envelope:
        corr_params['corrected_file'] = out_filename
        env_config.AddSection('EnvelopeCorrection', corr_params)
        env_config.Export(env_metadata_filename)
        return out_mi, MI.MIfile(envelope_filename, env_metadata_filename)
    else:
        return out_mi
