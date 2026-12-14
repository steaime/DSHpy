"""Tests for DSH.RatioMaps (formerly NonAffMaps): ratio of two sets of correlation maps."""
import os

import numpy as np
import pytest
from scipy import ndimage, signal

from DSH import Config, CorrMaps as CM, Kernel as K, MIfile as MI
from DSH import RatioMaps as RaM
from DSH import SharedFunctions as sf

T, H, W = 20, 16, 24
Q1, Q2 = 1.0, 2.0


def write_corrmaps(folder, maps, fps=2.0):
    """Writes correlation maps {lag: 3D array (t, y, x)} as CorrMaps would (CorrMap_d<lag>.dat and
    CorrMapsConfig.ini) and loads them with CorrMaps.LoadFromConfig()"""
    folder = str(folder)
    shape = list(next(iter(maps.values())).shape)
    img = MI.MIfile(None, {'hdr_len': 0, 'shape': shape, 'px_format': 'f', 'fps': fps, 'px_size': 1.0})
    ker = K.Kernel()
    ker.Initialize((3, 3), 'Gauss', {'sigma': 1.0}, padding=True)
    cmaps = CM.CorrMaps(img, folder, sorted(lag for lag in maps if lag != 0), ker)
    os.makedirs(folder, exist_ok=True)
    cmaps.ExportConfiguration()
    for lag, data in maps.items():
        fname = 'CorrMap_d0.dat' if lag == 0 else 'CorrMap_d' + str(lag).zfill(4) + '.dat'
        MI.MIfile(os.path.join(folder, fname), cmaps.outMetaData).WriteData(np.asarray(data, dtype=np.float32))
    return CM.LoadFromConfig(os.path.join(folder, 'CorrMapsConfig.ini'))


def msd_field(shape=(T, H, W), zero_frames=0):
    """Known, smooth, positive 'mean square displacement' m(t, y, x), 0 in the first zero_frames frames"""
    t, y, x = np.indices(shape, dtype=float)
    m = 0.2 + 0.3 * t / shape[0] + 0.25 * (1 + np.sin(2 * np.pi * x / shape[2])) * (1 + np.cos(2 * np.pi * y / shape[1]))
    m[:zero_frames] = 0
    return m


def corr_from_msd(m, q):
    """Correlation maps c = |g1|^2 = exp(-q^2 m / 3) for isotropic motion with mean square displacement m"""
    return np.exp(-q**2 * m / 3)


def read_maps(ratio_maps):
    stack = ratio_maps.GetMaps()
    res = {lag: stack.MIfiles[i].Read() for i, lag in enumerate(stack.IdxList)}
    ratio_maps.CloseMaps()
    return res


# ------------------------------------------------- NonAffMaps (version 1.1), as a reference

def old_kernel3d(specs):
    """NonAffMaps.LoadKernel() (version 1.1): 3D kernel (t, y, x) for the 3D convolution"""
    if specs['type'] == 'Gauss':
        size_xy, size_z = int(specs['sigma_xy'] * specs['cutoff']), int(specs['sigma_z'] * specs['cutoff'])
    else:
        size_xy, size_z = specs['size_xy'], specs['size_z']
    if specs['type'] == 'Flat':
        ker3D = np.ones([2 * size_z + 1, 2 * size_xy + 1, 2 * size_xy + 1])
    else:
        x = np.arange(-size_xy, size_xy + 1)
        z = np.arange(-size_z, size_z + 1)
        zz, yy, xx = np.meshgrid(z, x, x, indexing='ij')
        ker3D = np.exp(-(xx**2 + yy**2) / specs['sigma_xy']**2) * np.exp(-zz**2 / specs['sigma_z']**2)
    return ker3D / np.sum(ker3D)


def old_nonaffmaps(c1, c2, q1, q2, matrix=None, offset=None, smooth_kernel=None, norm_range=None, prefactor=3.0):
    """NonAffMaps.Compute() (version 1.1) on whole maps of one lag, with the prefactor as a parameter:
    normalization, 3D convolution, 3D affine transformation of maps 2, ln of the ratio"""
    matrix = np.reshape([1, 0, 0, 1] if matrix is None else matrix, (2, 2))
    offset = [0, 0] if offset is None else offset
    if norm_range is None:
        n1, n2 = 1.0, 1.0
    else:
        f0, f1, x0, y0, w, h = norm_range
        n1 = np.mean(c1[f0:f1, y0:y0 + h, x0:x0 + w])
        bk = ndimage.affine_transform(np.mean(c2[f0:f1], axis=0), matrix, offset=offset, output_shape=c1.shape[1:],
                                      order=1, mode='constant', cval=1.0)
        n2 = np.mean(bk[y0:y0 + h, x0:x0 + w])
    fw, bk = c1 / n1, c2 / n2
    if smooth_kernel is not None:
        fw = signal.convolve(fw, old_kernel3d(smooth_kernel), mode='same')
        bk = signal.convolve(bk, old_kernel3d(smooth_kernel), mode='same')
    m3 = np.array([[1, 0, 0], [0, matrix[0, 0], matrix[0, 1]], [0, matrix[1, 0], matrix[1, 1]]])
    bk = ndimage.affine_transform(bk, m3, offset=[0, offset[0], offset[1]], output_shape=fw.shape, order=1, mode='constant', cval=1.0)
    return np.log(fw / bk) * prefactor / (q2**2 - q1**2)


# ------------------------------------------------- smoothing kernel

def test_gauss_kernel_axes():
    """Regression (moved from test_models.py): the NonAffMaps Gauss kernel was built with np.meshgrid(x, y, z)
    ('xy' indexing), i.e. with axes (y, x, t), while the data (and the Flat kernel) are (t, y, x):
    the smoothing in time was applied along x."""
    specs = {'type': 'Gauss', 'sigma_xy': 1.0, 'sigma_z': 4.0, 'cutoff': 4.0}
    ker = RaM.GetSmoothingKernel(specs)
    flat = RaM.GetSmoothingKernel({'type': 'Flat', 'size_xy': 4, 'size_z': 16})
    assert ker.shape == flat.shape == (33, 9, 9)
    assert ker.sum() == pytest.approx(1.0)
    assert flat.sum() == pytest.approx(1.0)
    # widths (standard deviations) along (t, y, x): sigma/sqrt(2) (sigma is the 1/e half-width)
    coords = np.indices(ker.shape) - np.array(ker.shape)[:, None, None, None] // 2
    std = np.sqrt([np.sum(ker * c ** 2) for c in coords])
    np.testing.assert_allclose(std, np.array([4.0, 1.0, 1.0]) / np.sqrt(2), rtol=5e-3)  # sampled on pixels
    np.testing.assert_allclose(ker, old_kernel3d(specs))


@pytest.mark.parametrize('specs', [{'type': 'Gauss', 'sigma_xy': 1.5, 'sigma_z': 2.0, 'cutoff': 2.0},
                                   {'type': 'gauss', 'sigma_xy': 0.4, 'sigma_z': 1.2, 'cutoff': 3.0},
                                   {'type': 'Flat', 'size_xy': 2, 'size_z': 3},
                                   {'type': 'Flat', 'size_xy': 1, 'size_z': 0}])
def test_separable_smoothing_equals_3d_convolution(rng, specs):
    """The separable 1D filters (float32) give the 3D convolution of NonAffMaps (zero padding at the edges)"""
    data = rng.random((15, 12, 17)).astype(np.float32) + 0.5
    res = RaM.SmoothMaps(data, specs)
    assert res.dtype == np.float32 and res.shape == data.shape
    ref = signal.convolve(data.astype(float), old_kernel3d(RaM.ValidateSmoothKernel(specs)), mode='same')
    np.testing.assert_allclose(res, ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(RaM.GetSmoothingKernel(specs), old_kernel3d(RaM.ValidateSmoothKernel(specs)))
    np.testing.assert_array_equal(RaM.SmoothMaps(data, None), data)


def test_smooth_kernel_validation():
    """Regression: the error for an unknown kernel type used self.Kernel, which does not exist (AttributeError)"""
    with pytest.raises(ValueError, match='Mexican'):
        RaM.ValidateSmoothKernel({'type': 'Mexican'})
    with pytest.raises(ValueError, match='cutoff'):
        RaM.ValidateSmoothKernel({'type': 'Gauss', 'sigma_xy': 1, 'sigma_z': 1})
    with pytest.raises(ValueError, match='negative'):
        RaM.ValidateSmoothKernel({'type': 'Flat', 'size_xy': -1, 'size_z': 1})
    specs = {'type': 'flat', 'size_xy': '2', 'size_z': 3.0}
    assert RaM.ValidateSmoothKernel(specs) == {'type': 'Flat', 'size_xy': 2, 'size_z': 3}
    assert specs == {'type': 'flat', 'size_xy': '2', 'size_z': 3.0}  # not modified
    assert RaM.ValidateSmoothKernel("{'type':'Gauss','sigma_xy':1,'sigma_z':2,'cutoff':2}") == \
        {'type': 'Gauss', 'sigma_xy': 1.0, 'sigma_z': 2.0, 'cutoff': 2.0}
    assert RaM.GetKernelHalfSizes({'type': 'Gauss', 'sigma_xy': 1.5, 'sigma_z': 2.0, 'cutoff': 2.0}) == (4, 3)
    assert RaM.GetKernelHalfSizes(None) == (0, 0)
    # sigma = 0: no smoothing along that axis (NonAffMaps divided by 0)
    w_t, w_xy = RaM.GetSmoothingWeights({'type': 'Gauss', 'sigma_xy': 0, 'sigma_z': 1.0, 'cutoff': 2.0})
    np.testing.assert_allclose(w_xy, [1.0])
    np.testing.assert_allclose(w_t, np.exp(-np.arange(-2, 3) ** 2) / np.exp(-np.arange(-2, 3) ** 2).sum())


# ------------------------------------------------- ratio maps

def test_recovers_mean_square_displacement(tmp_path):
    """c = exp(-q^2 m / 3) for both sets of maps: RatioMaps (prefactor 3) recovers m, for all common lags"""
    m = msd_field()
    cm1 = write_corrmaps(tmp_path / 'c1', {0: np.ones((T, H, W)), 1: corr_from_msd(m, Q1), 2: corr_from_msd(2 * m, Q1),
                                           3: corr_from_msd(3 * m, Q1)})
    cm2 = write_corrmaps(tmp_path / 'c2', {0: np.ones((T, H, W)), 1: corr_from_msd(m, Q2), 2: corr_from_msd(2 * m, Q2),
                                           4: corr_from_msd(4 * m, Q2)})
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'out'), q_values=[Q1, Q2])
    rmaps.Compute()
    assert rmaps.lagList == [1, 2]
    out = tmp_path / 'out'
    assert sorted(f for f in os.listdir(out) if f.endswith('.dat')) == ['RatioMap_d0001.dat', 'RatioMap_d0002.dat']
    maps = read_maps(rmaps)
    assert sorted(maps) == [1, 2]
    for lag in [1, 2]:
        assert maps[lag].dtype == np.float32 and maps[lag].shape == (T, H, W)
        np.testing.assert_allclose(maps[lag], lag * m, rtol=1e-5, atol=1e-6)
    conf = Config.Config(str(out / 'RatioMapsConfig.ini'))
    assert conf.Get('ratiomap_metadata', 'shape', None, int) == [T, H, W]
    assert conf.Get('ratiomap_metadata', 'fps', None, float) == 2.0
    assert conf.Get('ratiomap_parameters', 'lags', None, int) == [1, 2]
    assert conf.Get('ratiomap_parameters', 'q_values', None, float) == [Q1, Q2]
    assert os.path.samefile(conf.Get('ratiomap_parameters', 'cmaps_1_folder'), tmp_path / 'c1')
    assert os.path.samefile(conf.Get('ratiomap_parameters', 'cmaps_2_folder'), tmp_path / 'c2')
    log = (out / sf.ANALYSIS_LOG_FNAME).read_text()
    assert 'RatioMaps.Compute' in log and 'started' in log and 'completed' in log


def test_log_false_and_no_q_values(tmp_path):
    """log=False: plain ratio (q_values and prefactor ignored); q_values=None: ln(ratio), no prefactor"""
    m = msd_field()
    c1, c2 = corr_from_msd(m, Q1), corr_from_msd(m, Q2)
    cm1 = write_corrmaps(tmp_path / 'c1', {1: c1})
    cm2 = write_corrmaps(tmp_path / 'c2', {1: c2})
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'ratio'), q_values=[Q1, Q2], prefactor=5.0, log=False)
    rmaps.Compute()
    np.testing.assert_allclose(read_maps(rmaps)[1], c1 / c2, rtol=1e-5)
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'lnratio'), prefactor=5.0)
    rmaps.Compute()
    np.testing.assert_allclose(read_maps(rmaps)[1], np.log(c1 / c2), rtol=1e-5)
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'pref'), q_values=[Q1, Q2], prefactor=6.0)
    rmaps.Compute()
    np.testing.assert_allclose(read_maps(rmaps)[1], 2 * m, rtol=1e-5)  # NonAffMaps prefactor: 2x the MSD
    with pytest.raises(ValueError, match='differ'):
        RaM.RatioMaps(cm1, cm2, str(tmp_path / 'x'), q_values=[1.0, -1.0])


@pytest.mark.parametrize('norm_range', [[0, 3], [0, 3, 2, 3, 5, 4]])
def test_norm_range(tmp_path, norm_range):
    """Maps are normalized by their mean over norm_range (here, frames where m = 0), also for maps 2 that need
    a transformation (the mean is taken over the transformed range)"""
    m = msd_field(zero_frames=3)
    a1, a2 = 0.8, 0.6
    c1 = a1 * corr_from_msd(m, Q1)
    c2 = a2 * corr_from_msd(m, Q2)
    cm1 = write_corrmaps(tmp_path / 'c1', {2: c1})
    # maps 2: flipped along x, with 4 more rows (2 above and 2 below)
    c2_img = np.full((T, H + 4, W), 0.1)
    c2_img[:, 2:2 + H, :] = c2[:, :, ::-1]
    cm2 = write_corrmaps(tmp_path / 'c2', {2: c2})
    cm2_flip = write_corrmaps(tmp_path / 'c2flip', {2: c2_img})
    for name, maps_2, matrix, offset in [('direct', cm2, None, None), ('flip', cm2_flip, [1, 0, 0, -1], [2, W - 1])]:
        rmaps = RaM.RatioMaps(cm1, maps_2, str(tmp_path / name), q_values=[Q1, Q2], norm_range=norm_range,
                              transform_matrix=matrix, transform_offset=offset)
        assert rmaps.IsIdentityTransform() == (matrix is None)
        rmaps.Compute()
        np.testing.assert_allclose(read_maps(rmaps)[2], m, rtol=1e-5, atol=1e-5, err_msg=name)
        rmaps_nonorm = RaM.RatioMaps(cm1, maps_2, str(tmp_path / (name + '_nonorm')), q_values=[Q1, Q2],
                                     transform_matrix=matrix, transform_offset=offset)
        rmaps_nonorm.Compute()
        np.testing.assert_allclose(read_maps(rmaps_nonorm)[2], m + np.log(a1 / a2) * 3 / (Q2**2 - Q1**2), rtol=1e-5, atol=1e-5)


def test_transform_flip(tmp_path):
    """Maps 2 are flipped along x and shifted along y (in a larger image): transform_matrix [1,0,0,-1] and
    transform_offset map pixels of maps 1 onto maps 2, and m is recovered"""
    m = msd_field()
    cm1 = write_corrmaps(tmp_path / 'c1', {1: corr_from_msd(m, Q1)})
    c2_img = np.full((T, H + 5, W + 3), 0.5)
    c2_img[:, 3:3 + H, :W] = corr_from_msd(m, Q2)[:, :, ::-1]
    cm2 = write_corrmaps(tmp_path / 'c2', {1: c2_img})
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'out'), q_values=[Q1, Q2],
                          transform_matrix=[[1, 0], [0, -1]], transform_offset=[3, W - 1])
    rmaps.Compute()
    res = read_maps(rmaps)[1]
    assert res.shape == (T, H, W)
    np.testing.assert_allclose(res, m, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('specs', [{'type': 'Gauss', 'sigma_xy': 1.2, 'sigma_z': 1.5, 'cutoff': 2.0},
                                   {'type': 'Flat', 'size_xy': 1, 'size_z': 2}, None])
def test_same_result_as_nonaffmaps(tmp_path, rng, specs):
    """Same result as NonAffMaps (3D convolution, 3D affine transformation; with prefactor 3) for a general
    affine transformation, with normalization and smoothing"""
    c1 = 0.3 + 0.6 * rng.random((T, H, W))
    c2 = 0.2 + 0.5 * rng.random((T, H, W))
    cm1 = write_corrmaps(tmp_path / 'c1', {3: c1})
    cm2 = write_corrmaps(tmp_path / 'c2', {3: c2})
    # offset: no input coordinate is an integer (an input pixel exactly on the edge is inside or outside depending on
    # the rounding of the platform, e.g. with fused multiply-add)
    matrix, offset = [0.9, 0.1, -0.05, 1.1], [1.31, -0.71]
    norm_range = [2, 8, 3, 2, 10, 9]
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'out'), q_values=[Q1, Q2], transform_matrix=matrix,
                          transform_offset=offset, smooth_kernel=specs, norm_range=norm_range)
    rmaps.Compute()
    ref = old_nonaffmaps(c1.astype(np.float32), c2.astype(np.float32), Q1, Q2, matrix, offset, specs, norm_range)
    np.testing.assert_allclose(read_maps(rmaps)[3], ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('matrix, offset', [([[0.8, 0.3], [-0.2, 1.1]], [2.51, -1.49]),  # partly outside of the input
                                            ([[1, 0], [0, -1]], [1, 18]),  # flip along x, shift along y
                                            ([[0.5, 0], [0, 0.5]], [0, 0])])
def test_affine_frame_by_frame_equals_3d(rng, matrix, offset):
    """The affine transformation acts on (y, x) only: frame by frame (with the interpolation indexes and weights
    computed once), it is the 3D transformation of NonAffMaps (linear interpolation, 1 outside of the input)"""
    data = rng.random((6, 14, 19)).astype(np.float32)
    m3 = np.eye(3)
    m3[1:, 1:] = matrix
    ref = ndimage.affine_transform(data, m3, offset=[0, *offset], output_shape=(6, 12, 15), order=1, mode='constant', cval=1.0)
    interp = RaM._AffineInterpolator(matrix, offset, (12, 15), (14, 19), cval=1.0)
    res = np.stack([interp(f) for f in data])
    assert res.dtype == np.float32
    np.testing.assert_allclose(res, ref, rtol=1e-6, atol=1e-7)


def test_affine_interpolator_nan():
    """At integer coordinates, neighbors with zero weight are not used: a NaN value stays in one pixel
    (scipy.ndimage.affine_transform() spreads it to the neighbors with zero weight)"""
    data = np.arange(42, dtype=np.float32).reshape(6, 7)
    data[2, 3] = np.nan
    flip = RaM._AffineInterpolator([[1, 0], [0, -1]], [0, 6], (6, 7), (6, 7))
    assert len(flip.terms) == 1
    assert np.argwhere(np.isnan(flip(data))).tolist() == [[2, 3]]
    half = RaM._AffineInterpolator([[1, 0], [0, 1]], [0, 0.5], (6, 6), (6, 7))
    assert np.argwhere(np.isnan(half(data))).tolist() == [[2, 2], [2, 3]]
    outside = RaM._AffineInterpolator(np.eye(2), [10, 10], (3, 3), (6, 7), cval=1.0)
    np.testing.assert_array_equal(outside(data), np.ones((3, 3)))


def make_pair(tmp_path, rng):
    """Two sets of random correlation maps, maps 2 in a larger image, with a general transformation"""
    c1 = 0.3 + 0.6 * rng.random((T, H, W))
    c2 = 0.2 + 0.5 * rng.random((T, H + 4, W + 2))
    cm1 = write_corrmaps(tmp_path / 'c1', {1: c1, 2: c1 ** 2})
    cm2 = write_corrmaps(tmp_path / 'c2', {1: c2, 2: c2 ** 2})
    kw = {'q_values': [Q1, Q2], 'transform_matrix': [1.05, 0.0, 0.1, -0.95], 'transform_offset': [1.2, W - 0.5],
          'norm_range': [0, 5, 2, 2, 8, 8]}
    return cm1, cm2, kw


@pytest.mark.parametrize('specs', [{'type': 'Gauss', 'sigma_xy': 1.0, 'sigma_z': 1.5, 'cutoff': 2.0},
                                   {'type': 'Flat', 'size_xy': 1, 'size_z': 2}])
@pytest.mark.parametrize('t_range', [None, [1, 17, 2]])
def test_chunks_give_same_result(tmp_path, rng, specs, t_range):
    """Processing in chunks (of 1 frame here, max_ram_gb tiny) gives the same result as all frames at once"""
    cm1, cm2, kw = make_pair(tmp_path, rng)
    res = {}
    for name, max_ram_gb in [('one', 10.0), ('chunks', 1e-9)]:
        rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / name), smooth_kernel=specs, t_range=t_range,
                              crop_roi=[2, 1, 15, 12], max_ram_gb=max_ram_gb, **kw)
        rmaps.Compute()
        res[name] = read_maps(rmaps)
    assert res['one'][1].shape == (T if t_range is None else 8, 12, 15)
    for lag in [1, 2]:
        np.testing.assert_allclose(res['chunks'][lag], res['one'][lag], rtol=1e-6, atol=1e-6)


def test_restricted_ranges_equal_restricted_full_maps(tmp_path, rng):
    """t_range and crop_roi only restrict where the ratio is computed: the result is the full result, restricted"""
    cm1, cm2, kw = make_pair(tmp_path, rng)
    specs = {'type': 'Gauss', 'sigma_xy': 1.0, 'sigma_z': 1.5, 'cutoff': 2.0}
    full = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'full'), smooth_kernel=specs, **kw)
    full.Compute()
    part = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'part'), smooth_kernel=specs, t_range=[3, 18, 1],
                         crop_roi=[5, 4, -1, 7], **kw)
    part.Compute()
    res_full, res_part = read_maps(full), read_maps(part)
    for lag in [1, 2]:
        np.testing.assert_allclose(res_part[lag], res_full[lag][3:18, 4:11, 5:], rtol=1e-6, atol=1e-6)
    # with a step, the frames of the restricted range are smoothed as the frames of the full range with that step
    stepped = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'stepped'), smooth_kernel=specs, t_range=[4, 15, 2], **kw)
    stepped.Compute()
    full_step = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'full_step'), smooth_kernel=specs, t_range=[0, -1, 2], **kw)
    full_step.Compute()
    np.testing.assert_allclose(read_maps(stepped)[2], read_maps(full_step)[2][2:8], rtol=1e-6, atol=1e-6)
    assert Config.Config(str(tmp_path / 'stepped' / 'RatioMapsConfig.ini')).Get('ratiomap_metadata', 'fps', None, float) == 1.0


def test_identity_transform_keeps_nan_local(tmp_path):
    """Regression: the identity transformation, the default, was applied as an affine transformation
    (and the normalization branch without transformation was never used): with linear interpolation,
    a NaN value in maps 2 spread to the neighboring pixels"""
    m = msd_field()
    c2 = corr_from_msd(m, Q2)
    c2[5, 7, 9] = np.nan
    cm1 = write_corrmaps(tmp_path / 'c1', {1: corr_from_msd(m, Q1)})
    cm2 = write_corrmaps(tmp_path / 'c2', {1: c2})
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'out'), q_values=[Q1, Q2], transform_matrix=[1, 0, 0, 1],
                          transform_offset=[0, 0], norm_range=[0, 10])
    assert rmaps.IsIdentityTransform()
    rmaps.Compute()
    res = read_maps(rmaps)[1]
    assert np.argwhere(np.isnan(res)).tolist() == [[5, 7, 9]]


def test_load_from_config_roundtrip(tmp_path, rng):
    cm1, cm2, kw = make_pair(tmp_path, rng)
    specs = {'type': 'Gauss', 'sigma_xy': 1.0, 'sigma_z': 1.5, 'cutoff': 2.0}
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'out'), smooth_kernel=specs, t_range=[0, 12], lag_range=[2, -1],
                          prefactor=2.5, max_ram_gb=0.5, **kw)
    rmaps.Compute()
    loaded = RaM.LoadFromConfig(str(tmp_path / 'out' / 'RatioMapsConfig.ini'))
    params, params_loaded = rmaps.GetConfiguration()['ratiomap_parameters'], loaded.GetConfiguration()['ratiomap_parameters']
    assert params_loaded == params
    assert loaded.smooth_kernel == specs and loaded.lagList == [2] and loaded.log is True
    assert os.path.samefile(loaded.corr_maps_1.outFolder, tmp_path / 'c1')
    np.testing.assert_array_equal(read_maps(loaded)[2], read_maps(rmaps)[2])
    # computing again from the loaded configuration gives the same maps
    loaded2 = RaM.LoadFromConfig(str(tmp_path / 'out' / 'RatioMapsConfig.ini'), outFolder=str(tmp_path / 'again'))
    loaded2.Compute()
    np.testing.assert_array_equal(read_maps(loaded2)[2], read_maps(rmaps)[2])


def test_kw_from_default_config_file():
    """The [ratiomap_parameters] of the default configuration file of dsh-corrmaps are all read
    (NonAffMaps read trans_bk_matrix and trans_bk_offset, while the file had transf_bk_matrix and transf_bk_offset)"""
    conf = Config.Config(os.path.join(os.path.dirname(os.path.abspath(RaM.__file__)), 'config', 'serial_corrmap_config.ini'))
    kw = RaM._get_kw_from_config(conf)
    assert set(kw) == set(RaM._get_kw_from_config())
    assert set(conf.GetKeys('ratiomap_parameters')) <= set(kw)
    assert kw['transform_matrix'] == [1, 0, 0, -1] and kw['transform_offset'] is not None
    assert kw['q_values'] is not None and kw['smooth_kernel']['type'] == 'Flat'


def test_bug_fixes(tmp_path):
    """Regressions of NonAffMaps: str() raised KeyError with a Gauss kernel ('size', 'padding');
    CloseMaps() failed if the maps were never loaded; lag_range[1] < 0 modified the list of the caller"""
    m = msd_field()
    cm1 = write_corrmaps(tmp_path / 'c1', {1: corr_from_msd(m, Q1), 2: corr_from_msd(m, Q1)})
    cm2 = write_corrmaps(tmp_path / 'c2', {1: corr_from_msd(m, Q2), 2: corr_from_msd(m, Q2)})
    lag_range = [2, -1]
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'out'), lag_range=lag_range,
                          smooth_kernel={'type': 'Gauss', 'sigma_xy': 1.0, 'sigma_z': 1.0, 'cutoff': 2.0})
    assert 'sigma_xy=1.0' in str(rmaps) and '[5, 5, 5]' in str(rmaps)
    rmaps.CloseMaps()
    rmaps.Compute()
    assert lag_range == [2, -1] and rmaps.lag_range == [2, -1]
    assert rmaps.lagList == [2]
    assert 'lag times (01)' in str(rmaps)
    rmaps.GetMaps()
    rmaps.CloseMaps()
    rmaps.CloseMaps()


def test_compute_closes_only_its_own_files(tmp_path, monkeypatch):
    """Regression: Compute() closed the files of the stacks of correlation maps kept by the CorrMaps objects
    (CorrMaps.GetCorrMaps()), which it does not own: reading them afterwards failed (e.g. Plotter.CorrMap(): 'NoneType'
    object has no attribute 'seek'). The files of the lags that are not common to both sets of maps were left open
    instead (on Windows, they could not be deleted). Now Compute() reads the maps with stacks of its own, and closes
    all their files, also when there is an error"""
    m = msd_field(zero_frames=3)
    cm1 = write_corrmaps(tmp_path / 'c1', {0: np.ones((T, H, W)), 1: corr_from_msd(m, Q1), 3: corr_from_msd(3 * m, Q1)})
    cm2 = write_corrmaps(tmp_path / 'c2', {0: np.ones((T, H, W)), 1: corr_from_msd(m, Q2), 4: corr_from_msd(4 * m, Q2)})
    stack_1 = cm1.GetCorrMaps()
    assert all(mi.IsOpenReading() for mi in stack_1.MIfiles)
    # MIfiles opened by Compute()
    opened = []
    open_for_reading = MI.MIfile.OpenForReading

    def recording_open(self, *args, **kwargs):
        opened.append(self)
        return open_for_reading(self, *args, **kwargs)
    monkeypatch.setattr(MI.MIfile, 'OpenForReading', recording_open)
    rmaps = RaM.RatioMaps(cm1, cm2, str(tmp_path / 'out'), q_values=[Q1, Q2], norm_range=[0, 3])
    rmaps.Compute()
    assert len(opened) > 0 and not any(mi.IsOpenReading() for mi in opened)
    # the stack kept by the maps 1 is untouched, and can be read
    assert cm1.GetCorrMaps() is stack_1 and all(mi.IsOpenReading() for mi in stack_1.MIfiles)
    np.testing.assert_allclose(stack_1.MIfiles[stack_1.IdxList.index(3)].GetImage(5, cropROI=[2, 1, 6, 4]),
                               corr_from_msd(3 * m, Q1)[5, 1:5, 2:8], rtol=1e-6)
    cm1.CloseMaps()
    np.testing.assert_allclose(read_maps(rmaps)[1], m, rtol=1e-5, atol=1e-6)

    # also after an error while reading the maps
    def failing_time_mean(mifile, frames, region, max_frames):
        mifile.OpenForReading()
        raise RuntimeError('reading failed')
    monkeypatch.setattr(RaM, '_time_mean', failing_time_mean)
    opened.clear()
    with pytest.raises(RuntimeError, match='reading failed'):
        RaM.RatioMaps(cm1, cm2, str(tmp_path / 'err'), q_values=[Q1, Q2], norm_range=[0, 3]).Compute()
    assert len(opened) > 0 and not any(mi.IsOpenReading() for mi in opened)
    # on Windows, open files cannot be deleted
    for folder in ['c1', 'c2']:
        for fname in os.listdir(tmp_path / folder):
            if fname.endswith('.dat'):
                os.remove(tmp_path / folder / fname)


def test_input_errors(tmp_path):
    m = msd_field()
    cm1 = write_corrmaps(tmp_path / 'c1', {1: corr_from_msd(m, Q1)})
    cm2 = write_corrmaps(tmp_path / 'c2', {2: corr_from_msd(m, Q2)})
    cm3 = write_corrmaps(tmp_path / 'c3', {1: corr_from_msd(m, Q2)[:-1]})
    with pytest.raises(ValueError, match='No common lags'):
        RaM.RatioMaps(cm1, cm2, str(tmp_path / 'a')).Compute()
    with pytest.raises(ValueError, match='numbers of frames'):
        RaM.RatioMaps(cm1, cm3, str(tmp_path / 'b')).Compute()
    assert 'failed' in (tmp_path / 'b' / sf.ANALYSIS_LOG_FNAME).read_text()
    with pytest.raises(ValueError, match='norm_range'):
        RaM.RatioMaps(cm1, cm2, str(tmp_path / 'c'), norm_range=[0, 3, 1])
    with pytest.raises(ValueError, match='transform_matrix'):
        RaM.RatioMaps(cm1, cm2, str(tmp_path / 'c'), transform_matrix=[1, 0, 0])
