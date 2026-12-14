"""Ratio maps: ratio of two sets of correlation maps, pixel by pixel and lag by lag (class RatioMaps).

Typical use: maps of the mean square displacement along the component of the scattering vector that
differs between two sets of correlation maps, e.g. computed from light scattered at small and large angles
(a proxy for out-of-plane displacements). This module replaces NonAffMaps (up to version 1.1).
"""
import os
import logging
import numpy as np
from scipy import ndimage

from DSH import Config as cf
from DSH import MIfile as MI
from DSH import MIstack as MIs
from DSH import CorrMaps as CM
from DSH import SharedFunctions as sf

logger = logging.getLogger(__name__)

# Configuration file written in the output folder, its sections, and the prefix of the ratio maps MIfiles
CONFIG_FNAME = 'RatioMapsConfig.ini'
PARAMS_SECTION = 'ratiomap_parameters'
META_SECTION = 'ratiomap_metadata'
MAP_PREFIX = 'RatioMap_d'
# Configuration file of the correlation maps (in the folder of the correlation maps)
CORRMAPS_CONFIG_FNAME = 'CorrMapsConfig.ini'

# Supported smoothing kernels, with their required parameters
_KERNEL_KEYS = {'Gauss': ['sigma_xy', 'sigma_z', 'cutoff'], 'Flat': ['size_xy', 'size_z']}


def _get_kw_from_config(conf=None, section=PARAMS_SECTION):
    """Initialization parameters of RatioMaps from a section of a DSH.Config object

    Parameters
    ----------
    conf : DSH.Config object, or None to get the default parameters
    section : name of the section with the parameters

    Returns
    -------
    dict of keyword arguments of RatioMaps.__init__() (except the correlation maps and the output folder)
    """
    def_kw = {'q_values': None,
              'prefactor': 3.0,
              'log': True,
              'transform_matrix': None,
              'transform_offset': None,
              't_range': None,
              'crop_roi': None,
              'lag_range': None,
              'smooth_kernel': None,
              'norm_range': None,
              'max_ram_gb': 2.0}
    if (conf is None):
        return def_kw
    return {'q_values': conf.Get(section, 'q_values', def_kw['q_values'], float),
            'prefactor': conf.Get(section, 'prefactor', def_kw['prefactor'], float),
            'log': conf.Get(section, 'log', def_kw['log'], bool),
            'transform_matrix': conf.Get(section, 'transform_matrix', def_kw['transform_matrix'], float),
            'transform_offset': conf.Get(section, 'transform_offset', def_kw['transform_offset'], float),
            't_range': conf.Get(section, 't_range', def_kw['t_range'], int),
            'crop_roi': conf.Get(section, 'crop_roi', def_kw['crop_roi'], int),
            'lag_range': conf.Get(section, 'lag_range', def_kw['lag_range'], int),
            # dict, validated by RatioMaps
            'smooth_kernel': conf.Get(section, 'smooth_kernel', def_kw['smooth_kernel']),
            'norm_range': conf.Get(section, 'norm_range', def_kw['norm_range'], int),
            'max_ram_gb': conf.Get(section, 'max_ram_gb', def_kw['max_ram_gb'], float)}


def LoadFromConfig(config_file, outFolder=None):
    """Loads a RatioMaps object from a configuration file written by RatioMaps.ExportConfiguration()
    (RatioMapsConfig.ini)

    The two sets of correlation maps are loaded with CorrMaps.LoadFromConfig(), from the configuration
    file (CorrMapsConfig.ini) in their folders (cmaps_1_folder and cmaps_2_folder).

    Parameters
    ----------
    config_file : full path of the configuration file
    outFolder : folder of the ratio maps.
                If None, the folder written in the configuration file (out_folder) is used

    Returns
    -------
    RatioMaps object. Its maps, if they were computed, can be loaded with GetMaps()
    """
    config = cf.Config(config_file)
    if (outFolder is None):
        outFolder = config.Get(PARAMS_SECTION, 'out_folder')
    corr_maps = []
    for key in ['cmaps_1_folder', 'cmaps_2_folder']:
        folder = config.Get(PARAMS_SECTION, key)
        if folder is None:
            raise ValueError('RatioMaps.LoadFromConfig(): no {0} in section [{1}] of {2}'.format(key, PARAMS_SECTION, config_file))
        corr_maps.append(CM.LoadFromConfig(os.path.join(folder, CORRMAPS_CONFIG_FNAME), outFolder=folder))
    res = RatioMaps(corr_maps[0], corr_maps[1], outFolder, **_get_kw_from_config(config, PARAMS_SECTION))
    res.lagList = config.Get(PARAMS_SECTION, 'lags', None, int)
    if config.HasSection(META_SECTION):
        res.outMetaData = config.ToDict(section=META_SECTION)
    return res


def ValidateSmoothKernel(smooth_kernel):
    """Validated copy of the specifications of a smoothing kernel

    Parameters
    ----------
    smooth_kernel : None (no smoothing), or dict (or its string representation, as in configuration files):
                    {'type':'Gauss', 'sigma_xy':float, 'sigma_z':float, 'cutoff':float}
                    {'type':'Flat', 'size_xy':int, 'size_z':int}
                    The type is case insensitive. See RatioMaps for their meaning

    Returns
    -------
    None, or a new dict with the type ('Gauss' or 'Flat') and its parameters, with their types
    """
    if smooth_kernel is None:
        return None
    if isinstance(smooth_kernel, str):
        smooth_kernel = sf.StrParse(smooth_kernel)
    if not isinstance(smooth_kernel, dict) or 'type' not in smooth_kernel:
        raise ValueError('Smoothing kernel must be None or a dict with the kernel "type" and its parameters, not ' + repr(smooth_kernel))
    ker_type = {k.lower(): k for k in _KERNEL_KEYS}.get(str(smooth_kernel['type']).lower())
    if ker_type is None:
        raise ValueError('Kernel type "' + str(smooth_kernel['type']) + '" not supported: use one of ' + str(list(_KERNEL_KEYS)))
    missing = [k for k in _KERNEL_KEYS[ker_type] if k not in smooth_kernel]
    if missing:
        raise ValueError('{0} smoothing kernel: missing parameters {1} (it needs {2})'.format(ker_type, missing, _KERNEL_KEYS[ker_type]))
    cast = float if ker_type == 'Gauss' else int
    res = {'type': ker_type}
    for key in _KERNEL_KEYS[ker_type]:
        res[key] = cast(smooth_kernel[key])
        if res[key] < 0:
            raise ValueError('{0} smoothing kernel: {1} must not be negative ({2} given)'.format(ker_type, key, res[key]))
    return res


def GetKernelHalfSizes(smooth_kernel):
    """Half sizes of a smoothing kernel, in pixels: (half size along t, half size along y and x)

    'Gauss': int(sigma_z*cutoff), int(sigma_xy*cutoff). 'Flat': size_z, size_xy. No kernel (None): 0, 0
    """
    ker = ValidateSmoothKernel(smooth_kernel)
    if ker is None:
        return 0, 0
    if ker['type'] == 'Gauss':
        return int(ker['sigma_z'] * ker['cutoff']), int(ker['sigma_xy'] * ker['cutoff'])
    return ker['size_z'], ker['size_xy']


def _weights_1d(ker_type, half_size, sigma=None):
    """Normalized 1D weights, on 2*half_size+1 pixels"""
    if half_size == 0:
        return np.ones(1)
    x = np.arange(-half_size, half_size + 1, dtype=float)
    if ker_type == 'Gauss':
        w = np.exp(-np.square(x / sigma))
    else:
        w = np.ones_like(x)
    return w / np.sum(w)


def GetSmoothingWeights(smooth_kernel):
    """1D weights of a (separable) smoothing kernel: (weights along t, weights along y and x)

    'Gauss': exp(-t^2/sigma_z^2) and exp(-x^2/sigma_xy^2), on the pixels within the half sizes (see GetKernelHalfSizes)
    'Flat': constant weights on 2*size_z+1 and 2*size_xy+1 pixels. Each set of weights has unit sum.
    No kernel (None): weights [1], [1]
    """
    ker = ValidateSmoothKernel(smooth_kernel)
    if ker is None:
        return np.ones(1), np.ones(1)
    half_t, half_xy = GetKernelHalfSizes(ker)
    if ker['type'] == 'Gauss':
        return _weights_1d('Gauss', half_t, ker['sigma_z']), _weights_1d('Gauss', half_xy, ker['sigma_xy'])
    return _weights_1d('Flat', half_t), _weights_1d('Flat', half_xy)


def GetSmoothingKernel(smooth_kernel):
    """3D smoothing kernel, with axes (t, y, x) like the correlation maps, normalized to unit sum

    It is the outer product of the 1D weights (GetSmoothingWeights()). For the 'Gauss' kernel:
    exp(-(x^2+y^2)/sigma_xy^2 - t^2/sigma_z^2), i.e. sigma_xy and sigma_z are 1/e half-widths
    (standard deviations sigma/sqrt(2), unlike in DSH.Kernel, where sigma is the standard deviation)
    """
    w_t, w_xy = GetSmoothingWeights(smooth_kernel)
    return w_t[:, None, None] * w_xy[None, :, None] * w_xy[None, None, :]


def _smooth_frames(data, weights):
    """1D filter along the first axis (t) of a float32 3D array, with zero padding, as weighted sums of frames

    Same as scipy.ndimage.correlate1d(data, weights, axis=0, mode='constant', cval=0), faster: the
    operations are on whole (contiguous) frames, instead of lines of pixels across frames
    """
    half = len(weights) // 2
    num = data.shape[0]
    weights = np.asarray(weights, dtype=np.float32)
    res = np.zeros_like(data)
    tmp = np.empty(data.shape[1:], dtype=np.float32)
    for t in range(num):
        for k in range(max(-half, -t), min(half, num - 1 - t) + 1):
            np.multiply(data[t + k], weights[k + half], out=tmp)
            res[t] += tmp
    return res


def SmoothMaps(data, smooth_kernel, axes=(0, 1, 2)):
    """Smooths a 3D array (t, y, x) with a smoothing kernel, as separable 1D filters on float32 data

    Values beyond the edges of the array are 0: the result is the same as
    scipy.signal.convolve(data, GetSmoothingKernel(smooth_kernel), mode='same')

    Parameters
    ----------
    data : 3D array (t, y, x)
    smooth_kernel : kernel specifications (see ValidateSmoothKernel), or None (no smoothing)
    axes : smooth only along these axes (0: t, 1: y, 2: x)

    Returns
    -------
    smoothed array (float32). If there is nothing to smooth, data as a float32 array (not a copy, if it was float32)
    """
    res = np.asarray(data, dtype=np.float32)
    ker = ValidateSmoothKernel(smooth_kernel)
    if ker is None:
        return res
    w_t, w_xy = GetSmoothingWeights(ker)
    for axis in axes:
        w = w_t if axis == 0 else w_xy
        if len(w) > 1:
            if axis == 0:
                res = _smooth_frames(res, w)
            elif ker['type'] == 'Flat':
                res = ndimage.uniform_filter1d(res, len(w), axis=axis, mode='constant', cval=0.0)
            else:
                res = ndimage.correlate1d(res, w, axis=axis, mode='constant', cval=0.0)
    return res


class _AffineInterpolator():
    """Linear interpolation of 2D frames at the points matrix @ (y, x) + offset, for all pixels (y, x)
    of an output frame. The indexes and the weights are computed once, for all the frames to be transformed.

    Same result as scipy.ndimage.affine_transform(frame, matrix, offset=offset, output_shape=out_shape,
    order=1, mode='constant', cval=cval): points within the input frame (0 <= y <= rows-1, 0 <= x <= columns-1)
    are interpolated, the others are cval. Neighbors with zero weight are not used: at integer coordinates
    (e.g. for a flip), a NaN value does not spread to the neighboring pixels, as it does with affine_transform().
    """

    def __init__(self, matrix, offset, out_shape, in_shape, cval=1.0, dtype=np.float32):
        """
        Parameters
        ----------
        matrix : 2x2 matrix, acting on (row, column) coordinates
        offset : 2D vector
        out_shape : (rows, columns) of the output frames
        in_shape : (rows, columns) of the input frames
        cval : value of the points outside of the input frames
        dtype : data type of the calculation (and of the output)
        """
        matrix = np.asarray(matrix, dtype=float)
        y, x = np.indices(out_shape, dtype=float)
        yy = (matrix[0, 0] * y + matrix[0, 1] * x + offset[0]).ravel()
        xx = (matrix[1, 0] * y + matrix[1, 1] * x + offset[1]).ravel()
        rows, cols = in_shape
        valid = (yy >= 0) & (yy <= rows - 1) & (xx >= 0) & (xx <= cols - 1)
        self.out_shape, self.in_shape, self.cval, self.dtype = tuple(out_shape), tuple(in_shape), cval, dtype
        # positions of the valid output pixels (None: all)
        self.pos = None if np.all(valid) else np.flatnonzero(valid)
        yy, xx = yy[valid], xx[valid]
        i0, j0 = np.floor(yy).astype(np.intp), np.floor(xx).astype(np.intp)
        fy, fx = yy - i0, xx - j0
        i1, j1 = np.minimum(i0 + 1, rows - 1), np.minimum(j0 + 1, cols - 1)
        idx = [i0 * cols + j0, i0 * cols + j1, i1 * cols + j0, i1 * cols + j1]
        wts = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]
        # neighbors with zero weight read the neighbor with the largest weight instead (0 * NaN would be NaN)
        main, best = idx[0].copy(), wts[0].copy()
        for k, w in zip(idx[1:], wts[1:]):
            better = w > best
            main[better], best[better] = k[better], w[better]
        # (flat indexes, weights) of the neighbors, skipping those with zero weight everywhere
        self.terms = [(np.where(w != 0, k, main), w.astype(dtype)) for k, w in zip(idx, wts) if np.any(w != 0)]

    def __call__(self, frame, out=None):
        """Transformed frame (2D array with shape out_shape). If out is given, the result is written there"""
        values = np.ravel(frame)
        res = None
        for k, w in self.terms:
            term = np.take(values, k).astype(self.dtype, copy=False)
            term *= w
            if res is None:
                res = term
            else:
                res += term
        if res is None:
            res = np.zeros(0, dtype=self.dtype)
        if self.pos is not None:
            full = np.full(int(np.prod(self.out_shape)), self.cval, dtype=self.dtype)
            full[self.pos] = res
            res = full
        res = res.reshape(self.out_shape)
        if out is None:
            return res
        out[...] = res
        return out


def _source_region(rect, matrix, offset, shape, margin=0):
    """Smallest region of an image with given shape that contains the points matrix @ (y, x) + offset
    for (y, x) in the rectangle rect, with their neighbors for linear interpolation and `margin` more pixels

    Parameters
    ----------
    rect : [row_start, row_end, col_start, col_end] (ends excluded)
    matrix, offset : affine transformation (2x2 matrix, 2D vector) acting on (row, column) coordinates
    shape : (number of rows, number of columns) of the image
    margin : additional pixels on each side

    Returns
    -------
    [row_start, row_end, col_start, col_end], within the image (at least one pixel)
    """
    corners = np.array([[y, x] for y in (rect[0], rect[1] - 1) for x in (rect[2], rect[3] - 1)], dtype=float)
    pts = corners @ np.asarray(matrix, dtype=float).T + np.asarray(offset, dtype=float)
    lo = np.floor(pts.min(axis=0)).astype(int) - 1 - margin
    hi = np.ceil(pts.max(axis=0)).astype(int) + 2 + margin
    res = []
    for ax in range(2):
        start = int(np.clip(lo[ax], 0, shape[ax] - 1))
        res += [start, int(np.clip(hi[ax], start + 1, shape[ax]))]
    return res


def _read_block(mifile, frames, region):
    """Reads frames of an MIfile, restricted to a region, as a float32 array

    Parameters
    ----------
    mifile : MIfile object
    frames : range of frame indexes
    region : [row_start, row_end, col_start, col_end] (ends excluded)
    """
    r0, r1, c0, c1 = region
    height, width = int(mifile.ImageHeight()), int(mifile.ImageWidth())
    full_rows = (r0 == 0 and r1 == height)
    if full_rows and frames.step == 1:
        # one single read of contiguous frames
        res = np.asarray(mifile.Read(zRange=[frames.start, frames.stop, 1]), dtype=np.float32)
        if (c0 != 0 or c1 != width):
            res = np.ascontiguousarray(res[:, :, c0:c1])
        return res
    res = np.empty((len(frames), r1 - r0, c1 - c0), dtype=np.float32)
    mifile.OpenForReading()
    for i, t in enumerate(frames):
        # full image rows are read in one block, then cropped
        img = mifile.GetImage(t, cropROI=None if full_rows else [0, r0, width, r1 - r0])
        res[i] = img[:, c0:c1]
    return res


def _time_mean(mifile, frames, region, max_frames):
    """Average over time (NaN values excluded) of frames of an MIfile restricted to a region, reading
    at most max_frames frames at once. Returns a 2D float64 array (NaN where all values are NaN)"""
    r0, r1, c0, c1 = region
    tot = np.zeros((r1 - r0, c1 - c0))
    cnt = np.zeros((r1 - r0, c1 - c0))
    for start in range(frames.start, frames.stop, max_frames * frames.step):
        block = _read_block(mifile, range(start, min(frames.stop, start + max_frames * frames.step), frames.step), region)
        valid = np.isfinite(block)
        tot += np.sum(np.where(valid, block, 0), axis=0, dtype=np.float64)
        cnt += np.sum(valid, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return tot / cnt


def _nanmean(arr):
    """Mean of the finite values of an array (NaN if there are none)"""
    valid = np.isfinite(arr)
    return float(np.mean(arr[valid])) if np.any(valid) else np.nan


class RatioMaps():
    """Ratio of two sets of correlation maps, on their common lags

    For every lag tau common to the two sets of correlation maps (lag 0, the contrast, excluded),
    the ratio maps are:

        R(t, r, tau) = prefactor * ln( [S c1(t, r, tau) / n1(tau)] / [S c2(t, A r + b, tau) / n2(tau)] ) / (q2^2 - q1^2)

    where:
    - c1, c2 are the two sets of correlation maps (corr_maps_1, corr_maps_2), at time t and pixel r = (y, x)
    - S is the (optional) smoothing in time and space with the kernel smooth_kernel
    - A, b are the affine transformation (transform_matrix, transform_offset) that maps the pixels of
      maps 1 onto those of maps 2 (default: identity). Maps 2 are evaluated at A r + b by linear interpolation,
      and are 1 outside of their images
    - n1(tau), n2(tau) are normalization factors: the mean of each set of maps over norm_range
      (for maps 2: over the pixels A r + b, r in norm_range). They are 1 if norm_range is None.
      The maps are first averaged in time, pixel by pixel, over the frames of norm_range, then over its pixels
      (for maps 2, the time averages are interpolated at the pixels A r + b). NaN values are excluded from both
      averages: if some pixels have NaN values on some frames, the result is not the mean of all the valid values
    - q1, q2 are the scattering vectors (q_values = [q1, q2]) of the two sets of maps.
      If q_values is None, there is no prefactor and no division by (q2^2 - q1^2): R = ln(ratio).
    If log is False, R is the plain ratio [S c1 / n1] / [S c2 / n2] (q_values and prefactor are ignored).
    The order of operations is: normalization, smoothing, transformation of maps 2, ratio.

    The default prefactor (3) gives the mean square displacement. Correlation maps are normalized intensity
    correlations, c ~ |g1|^2. For isotropic motion, |g1|^2 = exp(-q^2 <dr^2> / 3), where q is the component
    of the scattering vector entering the speckle decorrelation and <dr^2> the mean square displacement
    (in 3D), so that ln(c1/c2) = (q2^2 - q1^2) <dr^2> / 3, and R = <dr^2>.
    (NonAffMaps, up to version 1.1, used a prefactor 6.)

    Coordinates: t, y, x are the frame and pixel indexes of the correlation maps (as saved in their MIfiles).
    The affine transformation acts on (y, x) = (row, column), as scipy.ndimage.affine_transform():
    (y2, x2) = A @ (y1, x1) + b. t_range and crop_roi restrict the frames and pixels of maps 1 where R
    is computed: R on a restricted range is the same as R on the full maps, restricted to that range
    (in particular, the smoothing uses the frames and pixels just outside the range, when available).

    Memory: the maps are processed in chunks of frames, whose size is set by max_ram_gb. Chunks overlap
    by the half size of the smoothing kernel in time, so that the result does not depend on the chunk size.
    NaN values (e.g. the last frames of the correlation maps at large lags) only spread over the support
    of the smoothing kernel and of the linear interpolation (neighbors with nonzero weight).

    Output: one MIfile per lag in out_folder (RatioMap_d<lag, 4 digits>.dat, float32, shape (t, y, x)),
    with the configuration RatioMapsConfig.ini (sections [ratiomap_parameters] and [ratiomap_metadata]).
    """

    def __init__(self, corr_maps_1, corr_maps_2, out_folder, q_values=None, prefactor=3.0, log=True,
                 transform_matrix=None, transform_offset=None, t_range=None, crop_roi=None, lag_range=None,
                 smooth_kernel=None, norm_range=None, max_ram_gb=2.0):
        """Initialize RatioMaps

        Parameters
        ----------
        corr_maps_1 : CorrMaps object: correlation maps c1 (e.g. light scattered at small angles)
        corr_maps_2 : CorrMaps object: correlation maps c2 (e.g. light scattered at large angles).
                      They must have the same number of frames as corr_maps_1; their image shape can differ
        out_folder : folder where the ratio maps are saved (created if needed)
        q_values : None, or [q1, q2]: scattering vectors of the two sets of maps (the components that enter the
                   decorrelation). If None, R = ln(ratio), without prefactor
        prefactor : prefactor of the logarithm, if q_values is given. 3 gives the mean square displacement
        log : if True, R is the logarithm of the ratio (multiplied by prefactor/(q2^2-q1^2) if q_values is given).
              If False, R is the plain ratio
        transform_matrix : None (identity), 4 values [a, b, c, d] or 2x2 matrix [[a, b], [c, d]]: matrix A of the
                           affine transformation of the pixel coordinates (y, x) of maps 1 into those of maps 2
        transform_offset : None ([0, 0]) or [b_y, b_x]: offset b of the affine transformation
        t_range : None (all frames), or frames of maps 1 [start, end] or [start, end, step] (end excluded, -1: last frame)
        crop_roi : None (whole images), or region of maps 1 [topleft_x, topleft_y, width, height] (-1: up to the edge)
        lag_range : None (all common lags), or [min, max] (included; max < 0: no upper bound)
        smooth_kernel : None (no smoothing), or dict with the specifications of the smoothing kernel
                        (also as a string, as in configuration files):
                        {'type':'Gauss', 'sigma_xy':float, 'sigma_z':float, 'cutoff':float}: weights
                            exp(-(x^2+y^2)/sigma_xy^2 - t^2/sigma_z^2) (sigma: 1/e half-widths, in pixels and frames),
                            truncated at int(sigma_xy*cutoff) pixels and int(sigma_z*cutoff) frames from the center
                        {'type':'Flat', 'size_xy':int, 'size_z':int}: constant weights within size_xy pixels
                            and size_z frames from the center
                        The kernel is normalized to unit sum; values beyond the edges of the maps are 0
        norm_range : None (no normalization), or [frame_start, frame_end, topleft_x, topleft_y, width, height]
                     (or [frame_start, frame_end], for whole images): range of maps 1 where the normalization
                     factors n1, n2 are computed (frame_end excluded). Coordinates are those of the correlation maps,
                     regardless of t_range and crop_roi. For maps 2, the mean is taken over the transformed range
        max_ram_gb : approximate memory, in GB, used to process the maps (it sets the number of frames processed at once)
        """
        self.corr_maps_1 = corr_maps_1
        self.corr_maps_2 = corr_maps_2
        self.outFolder = out_folder
        self.q_values = None if q_values is None else [float(q) for q in q_values]
        if self.q_values is not None and len(self.q_values) != 2:
            raise ValueError('q_values must be None or [q1, q2], not ' + str(q_values))
        self.prefactor = float(prefactor)
        self.log = bool(log)
        if self.log and self.q_values is not None and self.q_values[0]**2 == self.q_values[1]**2:
            raise ValueError('q_values ' + str(self.q_values) + ': q1^2 and q2^2 must differ')
        self.transform_matrix = None if transform_matrix is None else [float(v) for v in np.ravel(transform_matrix)]
        if self.transform_matrix is not None and len(self.transform_matrix) != 4:
            raise ValueError('transform_matrix must be None, 4 values or a 2x2 matrix, not ' + str(transform_matrix))
        self.transform_offset = None if transform_offset is None else [float(v) for v in np.ravel(transform_offset)]
        if self.transform_offset is not None and len(self.transform_offset) != 2:
            raise ValueError('transform_offset must be None or 2 values, not ' + str(transform_offset))
        # copies: the lists given are never modified
        self.t_range = None if t_range is None else [int(v) for v in t_range]
        self.crop_roi = None if crop_roi is None else [int(v) for v in crop_roi]
        self.lag_range = None if lag_range is None else [int(v) for v in lag_range]
        self.smooth_kernel = ValidateSmoothKernel(smooth_kernel)
        self.norm_range = None if norm_range is None else [int(v) for v in norm_range]
        if self.norm_range is not None and len(self.norm_range) not in [2, 6]:
            raise ValueError('norm_range must be None, [frame_start, frame_end] or '
                             '[frame_start, frame_end, topleft_x, topleft_y, width, height], not ' + str(norm_range))
        self.max_ram_gb = float(max_ram_gb)
        if self.max_ram_gb <= 0:
            raise ValueError('max_ram_gb must be positive, not ' + str(max_ram_gb))
        self.lagList = None
        self.outMetaData = None
        self.ratioMapStack = None

    def __repr__(self):
        return '<RatioMaps class>'

    def __str__(self):
        str_res  = '\n|------------------|'
        str_res += '\n| RatioMaps class: |'
        str_res += '\n|------------------+---------------'
        str_res += '\n| CorrMaps 1       : ' + str(self.corr_maps_1.outFolder)
        str_res += '\n| CorrMaps 2       : ' + str(self.corr_maps_2.outFolder)
        str_res += '\n| output folder    : ' + str(self.outFolder)
        if (self.lagList is None):
            str_res += '\n| lag times        : [not computed yet]'
        else:
            str_res += '\n| lag times (' + str(len(self.lagList)).zfill(2) + ')   : ' + str(self.lagList)
        str_res += '\n| lag range        : ' + str(self.lag_range)
        str_res += '\n| image range      : ' + str(self.t_range)
        str_res += '\n| crop ROI         : ' + str(self.crop_roi)
        str_res += '\n| norm range       : ' + str(self.norm_range)
        str_res += '\n| Transform matrix : ' + str(self.transform_matrix)
        str_res += '\n| Transform offset : ' + str(self.transform_offset)
        if (self.smooth_kernel is None):
            str_res += '\n| Smoothing kernel : NONE'
        else:
            str_res += '\n| Smoothing kernel : ' + ', '.join('{0}={1}'.format(k, v) for k, v in self.smooth_kernel.items())
            half_t, half_xy = GetKernelHalfSizes(self.smooth_kernel)
            str_res += '\n| Kernel size (t,y,x): ' + str([2*half_t+1, 2*half_xy+1, 2*half_xy+1])
        if not self.log:
            str_res += '\n| Output           : ratio'
        elif self.q_values is None:
            str_res += '\n| Output           : ln(ratio)'
        else:
            str_res += '\n| Output           : {0} * ln(ratio) / (q2^2 - q1^2), q = {1}'.format(self.prefactor, self.q_values)
        str_res += '\n|------------------+---------------'
        return str_res

    def __del__(self):
        if getattr(self, 'ratioMapStack', None) is not None:
            self.CloseMaps()

    def _transform(self):
        """Matrix (2x2 array) and offset (2D array) of the affine transformation"""
        matrix = np.eye(2) if self.transform_matrix is None else np.reshape(self.transform_matrix, (2, 2))
        offset = np.zeros(2) if self.transform_offset is None else np.asarray(self.transform_offset)
        return matrix, offset

    def IsIdentityTransform(self):
        """True if the affine transformation of maps 2 is the identity"""
        matrix, offset = self._transform()
        return bool(np.array_equal(matrix, np.eye(2)) and not np.any(offset))

    def GetConfiguration(self):
        """Configuration of the ratio maps, written by ExportConfiguration()

        Returns
        -------
        dict of sections {section_name : dict of options}: [ratiomap_parameters] and, once the maps are computed,
        [ratiomap_metadata] (metadata of the MIfiles of the ratio maps)
        """
        res = {PARAMS_SECTION: {'out_folder': os.path.abspath(self.outFolder),
                               'cmaps_1_folder': os.path.abspath(self.corr_maps_1.outFolder),
                               'cmaps_2_folder': os.path.abspath(self.corr_maps_2.outFolder),
                               'q_values': self.q_values,
                               'prefactor': self.prefactor,
                               'log': self.log,
                               'transform_matrix': self.transform_matrix,
                               'transform_offset': self.transform_offset,
                               't_range': self.t_range,
                               'crop_roi': self.crop_roi,
                               'lag_range': self.lag_range,
                               'lags': self.lagList,
                               'smooth_kernel': self.smooth_kernel,
                               'norm_range': self.norm_range,
                               'max_ram_gb': self.max_ram_gb}}
        if self.outMetaData is not None:
            res[META_SECTION] = dict(self.outMetaData)
        return res

    def ExportConfiguration(self):
        """Writes the configuration (GetConfiguration()) to RatioMapsConfig.ini in the output folder"""
        sf.CheckCreateFolder(self.outFolder)
        cf.ExportDict(self.GetConfiguration(), os.path.join(self.outFolder, CONFIG_FNAME))

    def _common_lags(self, idx_1, idx_2):
        """Sorted lags common to two lists of lags, within lag_range, without 0"""
        common = sorted(lag for lag in set(idx_1).intersection(idx_2) if lag is not None and lag != 0)
        if self.lag_range is not None:
            lag_min, lag_max = self.lag_range[0], self.lag_range[1]
            common = [lag for lag in common if lag >= lag_min and (lag_max < 0 or lag <= lag_max)]
        return common

    def _geometry(self, mi_1, mi_2):
        """Frames, regions and chunk size of the calculation, from the MIfiles of the first lag. Returns a dict"""
        shape_1 = (mi_1.ImageNumber(), int(mi_1.ImageHeight()), int(mi_1.ImageWidth()))
        shape_2 = (mi_2.ImageNumber(), int(mi_2.ImageHeight()), int(mi_2.ImageWidth()))
        if shape_1[0] != shape_2[0]:
            raise ValueError('The two sets of correlation maps have different numbers of frames ({0} and {1})'.format(shape_1[0], shape_2[0]))
        num_t = shape_1[0]
        t_range = sf.ValidateRange(None if self.t_range is None else list(self.t_range), num_t, MinVal=0)
        t_range[1] = min(t_range[1], num_t)
        if t_range[2] < 1:
            raise ValueError('t_range step must be positive (t_range: ' + str(self.t_range) + ')')
        t_list = list(range(*t_range))
        if len(t_list) == 0:
            raise ValueError('No frames in t_range ' + str(self.t_range) + ' (the correlation maps have ' + str(num_t) + ' frames)')
        roi = MI.ValidateROI(None if self.crop_roi is None else list(self.crop_roi), shape_1[1:], replaceNone=True)
        roi = [int(v) for v in roi]
        # output rectangle, in pixels of maps 1: [row_start, row_end, col_start, col_end]
        rect = [roi[1], roi[1] + roi[3], roi[0], roi[0] + roi[2]]
        half_t, half_xy = GetKernelHalfSizes(self.smooth_kernel)
        # pixels of maps 1 needed to smooth the output rectangle
        region_1 = [max(0, rect[0] - half_xy), min(shape_1[1], rect[1] + half_xy),
                    max(0, rect[2] - half_xy), min(shape_1[2], rect[3] + half_xy)]
        # direct path (no interpolation) for the identity transformation
        direct = self.IsIdentityTransform() and shape_1[1:] == shape_2[1:]
        matrix, offset = self._transform()
        if direct:
            region_2, interpolator = region_1, None
        else:
            region_2 = _source_region(rect, matrix, offset, shape_2[1:], margin=half_xy)
            # transformation from output pixels (relative to rect) to pixels of the region of maps 2
            local_offset = matrix @ np.array([rect[0], rect[2]], dtype=float) + offset - np.array([region_2[0], region_2[2]])
            interpolator = _AffineInterpolator(matrix, local_offset, (roi[3], roi[2]),
                                               (region_2[1] - region_2[0], region_2[3] - region_2[2]), cval=1.0)
        area_1 = (region_1[1] - region_1[0]) * (region_1[3] - region_1[2])
        area_2 = (region_2[1] - region_2[0]) * (region_2[3] - region_2[2])
        area_out = roi[2] * roi[3]
        # approximate memory per frame (float32): read and smoothed copies of both maps, transformed maps 2 and result
        bytes_per_frame = 4 * (2 * area_1 + 2 * area_2 + 2 * area_out)
        chunk_frames = max(1, int(self.max_ram_gb * 2**30 // bytes_per_frame) - 2 * half_t)
        return {'num_t': num_t, 't_range': t_range, 't_list': t_list, 'roi': roi, 'rect': rect,
                'shape_1': shape_1, 'shape_2': shape_2, 'half_t': half_t, 'half_xy': half_xy,
                'region_1': region_1, 'region_2': region_2, 'direct': direct,
                'matrix': matrix, 'offset': offset, 'interpolator': interpolator, 'chunk_frames': chunk_frames}

    def _norm_factors(self, mi_1, mi_2, geom):
        """Normalization factors n1, n2 of the maps of one lag: averages over the pixels of norm_range of the time
        averages over its frames, NaN values excluded (see RatioMaps)"""
        if self.norm_range is None:
            return 1.0, 1.0
        num_t = geom['num_t']
        frames = sf.ValidateRange(list(self.norm_range[:2]), num_t, MinVal=0)
        frames = range(frames[0], min(frames[1], num_t), 1)
        if len(frames) == 0:
            raise ValueError('No frames in norm_range ' + str(self.norm_range))
        roi = MI.ValidateROI(list(self.norm_range[2:6]) if len(self.norm_range) > 2 else None, geom['shape_1'][1:], replaceNone=True)
        rect = [int(roi[1]), int(roi[1] + roi[3]), int(roi[0]), int(roi[0] + roi[2])]
        max_frames = geom['chunk_frames'] + 2 * geom['half_t']
        norm_1 = _nanmean(_time_mean(mi_1, frames, rect, max_frames))
        if geom['direct']:
            norm_2 = _nanmean(_time_mean(mi_2, frames, rect, max_frames))
        else:
            matrix, offset = geom['matrix'], geom['offset']
            region = _source_region(rect, matrix, offset, geom['shape_2'][1:])
            mean_2 = _time_mean(mi_2, frames, region, max_frames)
            local_offset = matrix @ np.array([rect[0], rect[2]], dtype=float) + offset - np.array([region[0], region[2]])
            interpolator = _AffineInterpolator(matrix, local_offset, (rect[1] - rect[0], rect[3] - rect[2]), mean_2.shape,
                                               cval=1.0, dtype=np.float64)
            norm_2 = _nanmean(interpolator(mean_2))
        return norm_1, norm_2

    def _process_chunk(self, mi_1, mi_2, norm_1, norm_2, out_frames, geom):
        """Ratio maps of one lag on a chunk of output frames (list of consecutive frames of t_list)"""
        step, half_t, num_t = geom['t_range'][2], geom['half_t'], geom['num_t']
        # frames to be read: the output frames, with half_t more frames on each side (if available)
        first = out_frames[0] - half_t * step
        while first < 0:
            first += step
        last = out_frames[-1] + half_t * step
        while last >= num_t:
            last -= step
        read_frames = range(first, last + 1, step)
        i0 = (out_frames[0] - first) // step
        rect = geom['rect']
        smoothed = []
        for mifile, norm, region in [(mi_1, norm_1, geom['region_1']), (mi_2, norm_2, geom['region_2'])]:
            data = _read_block(mifile, read_frames, region)
            data /= norm
            data = SmoothMaps(data, self.smooth_kernel, axes=[0])[i0:i0 + len(out_frames)]
            smoothed.append(SmoothMaps(data, self.smooth_kernel, axes=[1, 2]))
        region_1 = geom['region_1']
        res = smoothed[0][:, rect[0] - region_1[0]:rect[1] - region_1[0], rect[2] - region_1[2]:rect[3] - region_1[2]]
        if geom['direct']:
            den = smoothed[1][:, rect[0] - region_1[0]:rect[1] - region_1[0], rect[2] - region_1[2]:rect[3] - region_1[2]]
        else:
            # the affine transformation acts on (y, x) only: frame by frame
            den = np.empty(res.shape, dtype=np.float32)
            for i in range(len(out_frames)):
                geom['interpolator'](smoothed[1][i], out=den[i])
        with np.errstate(divide='ignore', invalid='ignore'):
            res = np.divide(res, den)
            if self.log:
                np.log(res, out=res)
                if self.q_values is not None:
                    res *= self.prefactor / (self.q_values[1]**2 - self.q_values[0]**2)
        return res

    def Compute(self):
        """Computes the ratio maps of all common lags and saves them in the output folder

        One MIfile per lag (RatioMap_d<lag>.dat), with the configuration (RatioMapsConfig.ini).
        The run is logged in the analysis log of the output folder (analysis_log.txt)
        """
        params = {'cmaps_1_folder': self.corr_maps_1.outFolder, 'cmaps_2_folder': self.corr_maps_2.outFolder,
                  'q_values': self.q_values, 'prefactor': self.prefactor, 'log': self.log,
                  'transform_matrix': self.transform_matrix, 'transform_offset': self.transform_offset,
                  't_range': self.t_range, 'crop_roi': self.crop_roi, 'lag_range': self.lag_range,
                  'smooth_kernel': self.smooth_kernel, 'norm_range': self.norm_range, 'max_ram_gb': self.max_ram_gb}
        with sf.LogAnalysisStep(self.outFolder, 'RatioMaps.Compute', params) as log_step:
            self._compute(log_step)

    def _compute(self, log_step):
        logger.info('RatioMaps.Compute() started! Result will be saved in folder ' + str(self.outFolder))
        # Stacks of correlation maps of this computation, whose files are closed at the end. The stacks kept by
        # the CorrMaps objects (CorrMaps.GetCorrMaps()) are not used: their files must stay open for their owners
        stack_1 = self.corr_maps_1._LoadCorrMaps(openMIfiles=False)
        stack_2 = self.corr_maps_2._LoadCorrMaps(openMIfiles=False)
        try:
            self._compute_lags(stack_1, stack_2, log_step)
        finally:
            stack_1.CloseAll()
            stack_2.CloseAll()

    def _compute_lags(self, stack_1, stack_2, log_step):
        """Ratio maps of all common lags of two stacks of correlation maps (see Compute())"""
        self.lagList = self._common_lags(stack_1.IdxList, stack_2.IdxList)
        if len(self.lagList) == 0:
            raise ValueError('No common lags (lag 0 excluded) in lag_range {0}: lags of maps 1: {1}, of maps 2: {2}'.format(
                self.lag_range, stack_1.IdxList, stack_2.IdxList))
        geom = self._geometry(stack_1.MIfiles[stack_1.IdxList.index(self.lagList[0])],
                              stack_2.MIfiles[stack_2.IdxList.index(self.lagList[0])])
        num_out = len(geom['t_list'])
        self.outMetaData = {'hdr_len': 0,
                            'gap_bytes': 0,
                            'shape': [num_out, geom['roi'][3], geom['roi'][2]],
                            'px_format': 'f',
                            'fps': stack_1.GetFPS() / geom['t_range'][2],
                            'px_size': stack_1.GetPixelSize()}
        self.ExportConfiguration()
        logger.info('{0} lags, maps of shape {1}, processed in chunks of {2} frames{3}'.format(
            len(self.lagList), self.outMetaData['shape'], geom['chunk_frames'],
            '' if geom['direct'] else '. Maps 2 transformed with matrix {0} and offset {1}'.format(geom['matrix'].tolist(), geom['offset'].tolist())))

        for lidx, lag in enumerate(self.lagList):
            logger.info('Now working on lag {0} ({1}/{2})'.format(lag, lidx + 1, len(self.lagList)))
            mi_1 = stack_1.MIfiles[stack_1.IdxList.index(lag)]
            mi_2 = stack_2.MIfiles[stack_2.IdxList.index(lag)]
            fname = MAP_PREFIX + str(lag).zfill(4) + '.dat'
            out_mi = MI.MIfile(os.path.join(self.outFolder, fname), self.outMetaData)
            try:
                norm_1, norm_2 = self._norm_factors(mi_1, mi_2, geom)
                logger.debug('Normalization factors: {0} (maps 1) and {1} (maps 2)'.format(norm_1, norm_2))
                for k0 in range(0, num_out, geom['chunk_frames']):
                    out_frames = geom['t_list'][k0:k0 + geom['chunk_frames']]
                    out_mi.WriteData(self._process_chunk(mi_1, mi_2, norm_1, norm_2, out_frames, geom), closeAfter=False)
            finally:
                out_mi.Close()
                # the maps of this lag are not needed anymore
                mi_1.Close()
                mi_2.Close()
            logger.info('Result saved to file ' + str(fname))
            log_step.Note('lag {0} saved ({1}/{2}, {3:.1f} s)'.format(lag, lidx + 1, len(self.lagList), log_step.Elapsed()))

    def GetMaps(self, openMIfiles=True):
        """Loads the ratio maps saved in the output folder

        Parameters
        ----------
        openMIfiles : if True, open all MIfiles for reading

        Returns
        -------
        MIstack of the ratio maps, one MIfile per lag (lags in IdxList)
        """
        if (self.ratioMapStack is None):
            self.ratioMapStack = MIs.LoadFolder(self.outFolder, config_fname=os.path.join(self.outFolder, CONFIG_FNAME),
                                                config_section=META_SECTION, mi_prefix=MAP_PREFIX, mi_ext='.dat',
                                                mi_sort='ASC', open_mifiles=openMIfiles)
        return self.ratioMapStack

    def CloseMaps(self):
        """Closes the MIfiles of the ratio maps, if they are loaded"""
        if (self.ratioMapStack is not None):
            self.ratioMapStack.CloseAll()
            self.ratioMapStack = None
