"""Tests for DSH.Kernel and DSH.CorrMaps (spatially resolved correlation maps).
RateMaps on correlation maps: test_ratemaps.py."""
import os

import numpy as np
import pytest

from DSH import Kernel as K
from DSH import CorrMaps as CM
from DSH import RateMaps as RM
from DSH import CorrModels as CMod


def gauss_kernel(shape=(7, 7), sigma=(2.0, 2.0), padding=False):
    ker = K.Kernel()
    ker.Initialize(shape, 'Gauss', {'sigma': sigma}, padding=padding)
    return ker


# ---------------------------------------------------------------- Kernel

def test_gauss_kernel_normalized_and_symmetric():
    m = gauss_kernel((9, 5), (2.5, 1.0)).ToMatrix()
    assert m.shape == (9, 5)
    assert m.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(m, m[::-1, ::-1])
    assert np.unravel_index(np.argmax(m), m.shape) == (4, 2)


def test_kernel_from_dict_roundtrip():
    ker = gauss_kernel((5, 7), (1.5, 2.0), padding=True)
    ker2 = K.Kernel(ker.ToDict())
    np.testing.assert_allclose(ker.ToMatrix(), ker2.ToMatrix())
    assert ker2.Padding and ker2.convolveMode == 'same'


def test_convolve_constant_image_is_unchanged():
    """With padding the edge normalization keeps a constant image constant."""
    img = np.full((20, 30), 3.0)
    for padding, shape in [(True, (20, 30)), (False, (14, 24))]:
        res = gauss_kernel(padding=padding).ConvolveImage(img)
        assert res.shape == shape
        np.testing.assert_allclose(res, 3.0)


@pytest.mark.parametrize('name', ['flat', 'Flat'])
def test_flat_kernel(name):
    """Regression: Initialize() accepted 'flat' but ToMatrix() checked for 'Flat'."""
    ker = K.Kernel()
    ker.Initialize((3, 3), name)
    np.testing.assert_allclose(ker.ToMatrix(), np.full((3, 3), 1 / 9))
    assert K.Kernel(ker.ToDict()).Type == 'flat'


def test_kernel_type_case_insensitive():
    ker = K.Kernel({'shape': '(5, 5)', 'type': 'gauss', 'sigma': '[1.0, 1.0]', 'padding': 'False'})
    np.testing.assert_allclose(ker.ToMatrix(), gauss_kernel((5, 5), (1.0, 1.0)).ToMatrix())


def test_kernel_does_not_share_convolve_kwargs():
    """Regression: the mutable default convolve_kwargs={} was modified and shared."""
    k1, k2 = gauss_kernel(), gauss_kernel()
    k1.convolve_kwargs['fillvalue'] = 5
    assert k2.convolve_kwargs['fillvalue'] == 0


@pytest.mark.parametrize('ker_type, shape, padding', [('Gauss', (11, 7), False), ('Gauss', (5, 9), True),
                                                      ('flat', (3, 5), False), ('flat', (7, 7), True),
                                                      ('Gauss', (4, 6), True)])
def test_separable_convolution(ker_type, shape, padding):
    """Kernel.Convolve() (one 1D convolution per axis; convolve2d for even sizes) gives scipy.signal.convolve2d,
    NaNs included"""
    from scipy import signal
    ker = K.Kernel()
    ker.Initialize(shape, ker_type, {'sigma': (2.0, 1.5)} if ker_type == 'Gauss' else {}, padding=padding)
    img = np.random.default_rng(1).random((40, 50))
    img[12, 20] = np.nan
    expected = signal.convolve2d(img, ker.ToMatrix(), mode=ker.convolveMode, **ker.convolve_kwargs)
    res = ker.Convolve(img)
    assert res.shape == expected.shape
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-14, equal_nan=True)
    np.testing.assert_array_equal(np.isnan(res), np.isnan(expected))


@pytest.mark.parametrize('shape', [(7, 7), (4, 6)])
def test_valid_convolution_of_small_images(shape):
    """Regression: without padding, Kernel.Convolve() of an image smaller than the kernel returned an empty array
    (separable kernels), where convolve2d raises ValueError (or swaps image and kernel). Now: ValueError.
    An image as large as the kernel gives one value; with padding, images can be smaller than the kernel"""
    from scipy import signal
    ker = K.Kernel()
    ker.Initialize(shape, 'Gauss', {'sigma': (2.0, 1.5)}, padding=False)
    rng = np.random.default_rng(2)
    for img_shape in [(shape[0] - 1, shape[1] - 1), (shape[0] - 1, shape[1] + 3), (shape[0] + 3, shape[1] - 1)]:
        with pytest.raises(ValueError, match='smaller than the kernel'):
            ker.Convolve(rng.random(img_shape))
    img = rng.random(shape)
    np.testing.assert_allclose(ker.Convolve(img), signal.convolve2d(img, ker.ToMatrix(), mode='valid'), rtol=1e-12)
    ker.SetPadding(True)
    small = rng.random((shape[0] - 1, shape[1] - 2))
    np.testing.assert_allclose(ker.Convolve(small), signal.convolve2d(small, ker.ToMatrix(), mode='same', **ker.convolve_kwargs),
                               rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------- CorrMaps

@pytest.fixture
def cmap_result(tmp_path, write_mifile, speckle_stack):
    """Stack: frames 0,1 identical speckle; frame 2 independent; frame 3 = frame 0 dimmed x0.5.

    Correlations are invariant on intensity rescaling, so:
      lag 1 from t=0 -> 1 (identical)
      lag 1 from t=1 -> ~0 (independent)
      lag 3 from t=0 -> 1 (same pattern, different brightness)
    """
    sp = speckle_stack(n_img=2, shape=(64, 80))
    data = np.stack([sp[0], sp[0], sp[1], 0.5 * sp[0]]).astype(np.float32)
    mi = write_mifile(data)
    out = str(tmp_path / 'cmaps')
    cm = CM.CorrMaps(mi, out, lagList=[1, 3], convKernel=gauss_kernel((11, 11), (3.0, 3.0)))
    maps = cm.Compute(return_maps=True)
    return cm, maps, out


@pytest.mark.parametrize('padding', [False, True])
def test_corrmaps_without_crop_roi(tmp_path, write_mifile, speckle_stack, padding):
    """Regression: with cropROI=None and no padding, uint64 image size - int kernel size
    gave a float shape and np.empty() crashed."""
    mi = write_mifile(speckle_stack(n_img=2, shape=(32, 32)).astype(np.float32))
    cm = CM.CorrMaps(mi, str(tmp_path / 'c'), lagList=[1], convKernel=gauss_kernel(padding=padding))
    maps = cm.Compute(return_maps=True)
    assert maps[1].shape == ((2, 32, 32) if padding else (2, 26, 26))


def test_corrmaps_crop_roi(tmp_path, write_mifile, speckle_stack):
    data = speckle_stack(n_img=2, shape=(40, 50)).astype(np.float32)
    data[1] = data[0]
    mi = write_mifile(data)
    cm = CM.CorrMaps(mi, str(tmp_path / 'c'), lagList=[1], convKernel=gauss_kernel(),
                     cropROI=[10, 5, 30, 20])
    maps = cm.Compute(return_maps=True)
    assert maps[1].shape == (2, 14, 24)
    np.testing.assert_allclose(maps[1][0], 1.0, atol=1e-5)


def test_corrmaps_output_shape_and_files(cmap_result):
    cm, maps, out = cmap_result
    # d0 + one map per lag; 'valid' convolution shrinks images by kernel-1
    assert len(maps) == 3
    for m in maps:
        assert m.shape == (4, 64 - 10, 80 - 10)
    for fname in ['CorrMap_d0.dat', 'CorrMap_d0001.dat', 'CorrMap_d0003.dat', 'CorrMapsConfig.ini']:
        assert os.path.isfile(os.path.join(out, fname))


def test_corrmaps_contrast_of_speckle(cmap_result):
    """d0 = <I^2>/<I>^2 - 1 is the speckle contrast: ~1 for fully developed speckle
    (somewhat less here because the averaging window holds only a few speckles)."""
    _, maps, _ = cmap_result
    d0 = maps[0]
    assert 0.6 < np.nanmean(d0[0]) < 1.2


def test_corrmaps_physics(cmap_result):
    _, maps, _ = cmap_result
    lag1, lag3 = maps[1], maps[2]
    np.testing.assert_allclose(lag1[0], 1.0, atol=1e-5)      # identical frames
    assert abs(np.nanmean(lag1[1])) < 0.1                    # independent speckles
    np.testing.assert_allclose(lag3[0], 1.0, atol=1e-5)      # intensity-rescaled copy


def test_corrmaps_out_of_range_pairs_are_nan(cmap_result):
    """Regression: for t+tau beyond the last image, index -1 was used as a Python index,
    silently correlating with the LAST loaded image instead of giving NaN."""
    _, maps, _ = cmap_result
    # stack has 4 images: lag 3 is only defined for t=0, lag 1 for t=0..2
    assert np.all(np.isnan(maps[2][1:]))
    assert np.all(np.isnan(maps[1][3]))
    assert np.all(np.isfinite(maps[1][:3]))


def test_corr_timetrace_of_one_pixel(cmap_result):
    """Regression: the time trace of a single pixel failed with NumPy 2.5
    (ValueError: setting an array element with a sequence)."""
    cm, maps, _ = cmap_result
    trace = cm.GetCorrTimetrace([10, 20])  # [lag (d0 first), time]
    np.testing.assert_allclose(trace, np.array([m[:, 10, 20] for m in maps]), equal_nan=True)
    cm.CloseMaps()


def test_corrmaps_trim_end_nans(tmp_path, write_mifile, speckle_stack):
    mi = write_mifile(speckle_stack(n_img=4, shape=(30, 30)).astype(np.float32))
    cm = CM.CorrMaps(mi, str(tmp_path / 'c'), lagList=[1, 3], convKernel=gauss_kernel())
    maps = cm.Compute(return_maps=True, trim_endNaNs=True)
    assert maps[1].shape[0] == 3 and maps[2].shape[0] == 1
    assert np.all(np.isfinite(maps[1])) and np.all(np.isfinite(maps[2]))


def test_corrmaps_trim_end_nans_with_image_step(tmp_path, write_mifile, speckle_stack):
    """Regression: with trim_endNaNs, the number of frames saved was the number of images of imgRange minus the lag
    (minus save_tRange[0]), mixing frames and images: with one frame every 2 images, valid frames were dropped, and
    with save_tRange NaN frames were kept. Now the frames whose image t+tau exists are saved, and only them"""
    mi = write_mifile(speckle_stack(n_img=17, shape=(16, 16)).astype(np.float32))
    kw = dict(lagList=[1, 3, 7], convKernel=gauss_kernel((5, 5), (1.5, 1.5), padding=True), imgRange=[1, 16, 2])
    full = CM.CorrMaps(mi, str(tmp_path / 'full'), **kw).Compute(return_maps=True)
    # images 1, 3, ..., 15 (8 frames) of 17: the images t+tau (up to 16) exist for 8, 7 and 5 frames
    trimmed = CM.CorrMaps(mi, str(tmp_path / 'trim'), **kw).Compute(return_maps=True, trim_endNaNs=True)
    assert [m.shape[0] for m in trimmed[1:]] == [8, 7, 5]
    for cur, ref in zip(trimmed[1:], full[1:]):
        np.testing.assert_array_equal(cur, ref[:len(cur)])
        assert np.all(np.isfinite(cur)) and np.all(np.isnan(ref[len(cur):]))
    # frames 1, 3, 5, 7: images 3, 7, 11, 15
    part = CM.CorrMaps(mi, str(tmp_path / 'part'), **kw).Compute(return_maps=True, trim_endNaNs=True, save_tRange=[1, 8, 2])
    assert [m.shape[0] for m in part[1:]] == [4, 3, 2]
    for cur, ref in zip(part[1:], full[1:]):
        np.testing.assert_array_equal(cur, ref[1:8:2][:len(cur)])
        assert np.all(np.isfinite(cur))


def test_corrmaps_save_trange_beyond_the_images(tmp_path, write_mifile, speckle_stack):
    """Regression: a save_tRange ending beyond the images of imgRange raised IndexError, after writing the first
    files (and the list given was modified). Now it stops at the last image of imgRange"""
    mi = write_mifile(speckle_stack(n_img=9, shape=(16, 16)).astype(np.float32))
    kw = dict(lagList=[1, 2], convKernel=gauss_kernel((5, 5), (1.5, 1.5), padding=True), imgRange=[1, 9, 2])
    full = CM.CorrMaps(mi, str(tmp_path / 'full'), **kw).Compute(return_maps=True)
    save_t_range = [1, 10, 2]
    maps = CM.CorrMaps(mi, str(tmp_path / 'part'), **kw).Compute(return_maps=True, save_tRange=save_t_range)
    assert save_t_range == [1, 10, 2]
    for cur, ref in zip(maps[1:], full[1:]):
        np.testing.assert_array_equal(cur, ref[[1, 3]])


def test_corrmaps_lag_zero_is_ignored(tmp_path, write_mifile, speckle_stack):
    """Regression: lag 0 in lagList wrote its correlation maps (1 everywhere) in CorrMap_d0.dat, in place of the
    contrast (version 1.1 wrote them in CorrMap_d0000.dat), also with save_autocorr=False. Now lag 0 is removed,
    with a warning"""
    mi = write_mifile(speckle_stack(n_img=4, shape=(20, 24)).astype(np.float32))
    ref = CM.CorrMaps(mi, str(tmp_path / 'ref'), [1, 2], gauss_kernel(padding=True)).Compute(return_maps=True)
    lags = [0, 1, 2]
    with pytest.warns(UserWarning, match='lag 0'):
        cm = CM.CorrMaps(mi, str(tmp_path / 'c'), lags, gauss_kernel(padding=True))
    assert cm.lagList == [1, 2] and lags == [0, 1, 2]
    maps = cm.Compute(return_maps=True)
    assert len(maps) == 3
    for cur, exp in zip(maps, ref):
        np.testing.assert_array_equal(cur, exp)
    d0 = np.fromfile(os.path.join(cm.outFolder, 'CorrMap_d0.dat'), dtype=np.float32).reshape(ref[0].shape)
    np.testing.assert_array_equal(d0, ref[0])
    with pytest.warns(UserWarning, match='lag 0'):
        cm = CM.CorrMaps(mi, str(tmp_path / 'no_d0'), lags, gauss_kernel(padding=True))
    cm.Compute(save_autocorr=False)
    assert sorted(f for f in os.listdir(cm.outFolder) if f.endswith('.dat')) == ['CorrMap_d0001.dat', 'CorrMap_d0002.dat']


def test_corrmaps_compute_messages(tmp_path, write_mifile, speckle_stack, capsys):
    """Compute(silent=False) prints its steps. Regression: it also printed a debug line ('New function (updated
    04/12/26)') and the range after a doubled colon ('input range::')"""
    mi = write_mifile(speckle_stack(n_img=3, shape=(16, 16)).astype(np.float32))
    CM.CorrMaps(mi, str(tmp_path / 'c'), [1], gauss_kernel(padding=True)).Compute(silent=False)
    out = capsys.readouterr().out
    assert 'on whole input range: [0, 3, 1]' in out and 'STEP 3' in out
    assert 'New function' not in out and '::' not in out


def test_corr_values_default_not_flipped(cmap_result):
    """Regression: GetCorrValues() (and MIstack.GetValues()) with the default lagFlip=None returned the
    correlation between t-tau and t (flipped), instead of t and t+tau like GetCorrTimetrace()."""
    cm, maps, _ = cmap_result
    px = [10, 20]
    assert cm.GetCorrValues(px, 1, 1, lagFlip=False) == pytest.approx(maps[1][1, 10, 20])
    assert cm.GetCorrValues(px, 1, 1, lagFlip=True) == pytest.approx(1.0, abs=1e-5)  # frames 0 and 1
    assert cm.GetCorrValues(px, 1, 1) == pytest.approx(maps[1][1, 10, 20])
    assert cm.GetCorrValues(px, 1, 1, lagFlip=None) == pytest.approx(maps[1][1, 10, 20])
    np.testing.assert_allclose(cm.GetCorrValues(px, [0, 1, 2], [1, 3]),
                               cm.GetCorrTimetrace(px, zRange=[0, 3], lagList=[1, 3]), equal_nan=True)
    cm.CloseMaps()


def test_corr_values_flipped_with_image_step(tmp_path, write_mifile, speckle_stack):
    """Regression: with correlation maps every 2 images, flipped values compared the map frame t with the lag
    in images (t >= lag), so valid values were NaN: lag 2 at frame 1 is the pair of images (0, 2), map frame 0."""
    mi = write_mifile(speckle_stack(n_img=8, shape=(16, 16)).astype(np.float32))
    out = str(tmp_path / 'c')
    cm = CM.CorrMaps(mi, out, lagList=[2], imgRange=[0, 8, 2], convKernel=gauss_kernel((5, 5), (1.5, 1.5), padding=True))
    cm.Compute()
    np.broadcast_to(np.arange(4, dtype=np.float32)[:, None, None], (4, 16, 16)).tofile(os.path.join(out, 'CorrMap_d0002.dat'))
    np.testing.assert_allclose(cm.GetCorrValues([5, 5], [0, 1, 2, 3], 2, lagFlip=True), [np.nan, 0, 1, 2])
    np.testing.assert_allclose(cm.GetCorrValues([5, 5], [0, 1, 2, 3], 2), [0, 1, 2, 3])
    cm.CloseMaps()


def test_corrmaps_reload_from_disk(cmap_result):
    cm, maps, out = cmap_result
    cm2 = CM.LoadFromConfig(os.path.join(out, 'CorrMapsConfig.ini'), outFolder=out)
    stack = cm2.ReadAllCorrMaps()
    np.testing.assert_allclose(np.asarray(stack[1]), maps[1], equal_nan=True)
    cm2.CloseMaps()


# ---------------------------------------------------------------- Model correlation maps

def _model_corrmaps(tmp_path, write_mifile, speckle_stack, model, rate, fps=10.0, lags=(1, 2, 4),
                    n_img=12, img_step=1):
    """Correlation maps replaced by model(rate * lag / fps), with lag in image units.
    rate: 2D array (one rate per pixel)."""
    shape = rate.shape
    mi = write_mifile(speckle_stack(n_img=n_img, shape=shape).astype(np.float32), fps=fps)
    out = str(tmp_path / 'cmaps')
    cm = CM.CorrMaps(mi, out, lagList=list(lags), convKernel=gauss_kernel(padding=True),
                     imgRange=[0, n_img, img_step])
    cm.Compute()
    n_maps = len(range(0, n_img, img_step))
    for lag in lags:
        np.broadcast_to(model(rate * lag / fps), (n_maps,) + shape).astype(np.float32).tofile(
            os.path.join(out, 'CorrMap_d{0:04d}.dat'.format(lag)))
    return cm


def _known_velocity(shape=(10, 12)):
    rows, cols = np.indices(shape)
    return 0.1 + 0.005 * rows + 0.002 * cols


def _parab(q):
    return lambda displ: CMod.g2m1_parab(displ, q)


# ---------------------------------------------------------------- Coarse-grained correlation maps

def _block_mean(arr, b):
    ny, nx = arr.shape[0] // b, arr.shape[1] // b
    return arr[:ny * b, :nx * b].reshape(ny, b, nx, b).mean(axis=(1, 3))


def _cg_reference(arr, bin_xy, bin_t):
    """Average of a stack [t, y, x] on bin_t frames and bin_xy x bin_xy pixels (incomplete bins discarded)"""
    nt, ny, nx = arr.shape[0] // bin_t, arr.shape[1] // bin_xy, arr.shape[2] // bin_xy
    return arr[:nt * bin_t, :ny * bin_xy, :nx * bin_xy].reshape(nt, bin_t, ny, bin_xy, nx, bin_xy).mean(axis=(1, 3, 5))


def _read_log(folder):
    with open(os.path.join(folder, 'analysis_log.txt'), encoding='utf-8') as fh:
        return fh.read()


def test_load_merged_stack(tmp_path, write_mifile, speckle_stack, caplog):
    """MIstack(merged_fname, Load=True) reads a file merged by MIstack.CoarseGrain(merge=True), the same as the maps
    coarse-grained in separate files. Regression: every MIfile read from metadata written by MIstack.CoarseGrain()
    or Export() (with 'endian = ') logged a warning (endianness "None" not recognized)"""
    import logging
    from DSH import MIstack as MIs
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(4.25), _known_velocity())
    stack = cm.GetCorrMaps()
    separate = stack.CoarseGrain(bin_x=2, bin_t=3, out_path=str(tmp_path / 'separate'), n_threads=1)
    merged_fname = str(tmp_path / 'merged' / 'cg.dat')
    stack.CoarseGrain(bin_x=2, bin_t=3, out_path=merged_fname, merge=True, n_threads=1)
    with caplog.at_level(logging.WARNING):
        merged = MIs.MIstack(merged_fname, Load=True, StackType='tau')
    assert not [rec for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert merged.IdxList == separate.IdxList == [0, 1, 2, 4]
    assert merged.ImageShape() == separate.ImageShape() == (5, 6) and merged.ImgsPerMIfile == 4
    for merged_maps, separate_maps in zip(merged.ReadAll(), separate.ReadAll()):
        np.testing.assert_array_equal(merged_maps, separate_maps)
    np.testing.assert_array_equal(merged.GetTimetrace([1, 2], lagFlip='BOTH'), separate.GetTimetrace([1, 2], lagFlip='BOTH'))
    for st in [merged, separate, stack]:
        st.CloseAll()


def test_coarsegrain(tmp_path, write_mifile, speckle_stack):
    """CorrMaps.CoarseGrain() writes a correlation map folder: frames imgRange[2] x bin_t images apart, pixels bin_x
    times larger, maps averaged on the bins. The source maps are kept by default. CorrMaps.Compute() and
    CoarseGrain() write in the analysis logs"""
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(4.25), _known_velocity(), n_img=24, img_step=2)
    source = [np.asarray(m) for m in cm.ReadAllCorrMaps()]
    cm.CloseMaps()
    out = str(tmp_path / 'cg')
    cg = cm.CoarseGrain(out, bin_x=2, bin_t=3, n_threads=1)
    assert isinstance(cg, CM.CorrMaps) and cg.outFolder == out
    assert cg.imgRange == [0, 24, 6] and cg.lagList == [1, 2, 4]
    assert cg.outputShape == [4, 5, 6]
    assert cg.coarseGrain['bin_x'] == 2 and cg.coarseGrain['bin_t'] == 3 and cg.coarseGrain['bin_tau'] == 1
    assert cg.coarseGrain['source_folder'] == os.path.abspath(cm.outFolder)
    np.testing.assert_allclose(cg.coarseGrain['frame_centers'], [2, 8, 14, 20])
    maps = cg.ReadAllCorrMaps()
    assert len(maps) == 4
    for cg_map, src_map in zip(maps, source):
        np.testing.assert_allclose(cg_map, _cg_reference(src_map, 2, 3), rtol=1e-5)
    stack = cg.GetCorrMaps()
    assert stack.IdxList == [0, 1, 2, 4]
    assert stack.GetFPS() == pytest.approx(10.0 / 6) and stack.GetPixelSize() == pytest.approx(2 * cm.MIinput.GetPixelSize())
    cg.CloseMaps()
    # source maps kept (keep_original=True by default)
    for lag in [0, 1, 2, 4]:
        assert os.path.isfile(CM._corrmap_fname(cm.outFolder, lag))
    assert not [f for f in os.listdir(out) if f.startswith('cg_tmp_')]
    assert 'CorrMaps.Compute' in _read_log(cm.outFolder)
    log = _read_log(out)
    assert 'CorrMaps.CoarseGrain' in log and 'completed' in log and 'deleted' not in log


def test_coarsegrain_lags(tmp_path, write_mifile, speckle_stack):
    """Lag 0 (d0) is never averaged with other lags: with bin_tau=2, lags 1 and 2 give lag 2 (rounded mean), lag 4 is
    discarded (incomplete group) and d0 is only averaged in space and time. With crop_roi and t_range"""
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(4.25), _known_velocity())
    source = [np.asarray(m) for m in cm.ReadAllCorrMaps()]
    cm.CloseMaps()
    cg = cm.CoarseGrain(str(tmp_path / 'cg'), bin_x=2, bin_tau=2, t_range=[2, 10, 2], crop_roi=[2, 1, 8, 6], n_threads=1)
    assert cg.lagList == [2] and cg.GetCorrMaps().IdxList == [0, 2]
    assert cg.imgRange == [2, 10, 2] and cg.outputShape == [4, 3, 4]
    assert cg.coarseGrain['source_lags_used'] == [1, 2]
    assert sorted(f for f in os.listdir(str(tmp_path / 'cg')) if f.endswith('.dat')) == ['CorrMap_d0.dat', 'CorrMap_d0002.dat']
    d0, lag2 = cg.ReadAllCorrMaps()
    crop = lambda arr: arr[2:10:2, 1:7, 2:10]
    np.testing.assert_allclose(d0, _cg_reference(crop(source[0]), 2, 1), rtol=1e-5)
    np.testing.assert_allclose(lag2, _cg_reference(crop(0.5 * (source[1] + source[2])), 2, 1), rtol=1e-5)
    cg.CloseMaps()


def test_coarsegrain_delete_original(tmp_path, write_mifile, speckle_stack):
    """keep_original=False: the source maps are deleted after coarse-graining (their configuration is kept), and the
    deletion is written in both analysis logs. out_folder must be another folder than the source maps"""
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(4.25), _known_velocity())
    with pytest.raises(ValueError, match='out_folder'):
        cm.CoarseGrain(cm.outFolder, bin_x=2)
    out = str(tmp_path / 'cg')
    cg = cm.CoarseGrain(out, bin_x=2, keep_original=False, n_threads=1)
    assert not [f for f in os.listdir(cm.outFolder) if f.startswith('CorrMap_d')]
    assert os.path.isfile(os.path.join(cm.outFolder, 'CorrMapsConfig.ini'))
    assert len(cg.ReadAllCorrMaps()) == 4
    cg.CloseMaps()
    assert 'deleted' in _read_log(cm.outFolder) and 'deleted' in _read_log(out)


def test_coarsegrained_reload_and_compute(tmp_path, write_mifile, speckle_stack):
    """LoadFromConfig() loads coarse-grained maps with their coarse-graining parameters. Compute() of coarse-grained
    maps computes the source maps from the images in a temporary folder and coarse-grains them: the same maps"""
    data = speckle_stack(n_img=10, shape=(30, 34)).astype(np.float32)
    data[1::2] = 0.8 * data[::2] + 0.2 * data[1::2]
    mi = write_mifile(data)
    cm = CM.CorrMaps(mi, str(tmp_path / 'cmaps'), lagList=[1, 2, 3], convKernel=gauss_kernel((5, 5), (1.5, 1.5)),
                     imgRange=[0, 10, 1])
    cm.Compute()
    out = str(tmp_path / 'cg')
    cg = cm.CoarseGrain(out, bin_x=3, bin_y=2, bin_t=2, bin_tau=2, n_threads=1)
    expected = [np.asarray(m) for m in cg.ReadAllCorrMaps()]
    cg.CloseMaps()
    cm.CloseMaps()

    reloaded = CM.LoadFromConfig(os.path.join(out, 'CorrMapsConfig.ini'))
    assert reloaded.coarseGrain == cg.coarseGrain
    assert reloaded.outputShape == cg.outputShape == [5, 13, 10]
    assert reloaded.imgRange == cg.imgRange == [0, 10, 2] and reloaded.lagList == [2]
    for exp, rel in zip(expected, reloaded.ReadAllCorrMaps()):
        np.testing.assert_array_equal(rel, exp)
    reloaded.CloseMaps()

    for fname in os.listdir(out):
        if fname.startswith('CorrMap_d'):
            os.remove(os.path.join(out, fname))
    maps = cg.Compute(return_maps=True)
    for exp, cur in zip(expected, maps):
        np.testing.assert_allclose(cur, exp, rtol=1e-5, equal_nan=True)
    assert sorted(os.listdir(out)) == ['CorrMap_d0.dat', 'CorrMap_d0002.dat', 'CorrMapsConfig.ini', 'analysis_log.txt']
    assert CM.LoadFromConfig(os.path.join(out, 'CorrMapsConfig.ini')).coarseGrain['source_folder'] == os.path.abspath(cm.outFolder)
    with pytest.raises(ValueError, match='save_tRange'):
        cg.Compute(save_tRange=[0, 2])
    cg.CloseMaps()


def test_coarsegrain_twice(tmp_path, write_mifile, speckle_stack):
    """Regression: maps coarse-grained twice had the pixel size of the images times the bin_x of the last step only,
    frame centers that ignored the bins in time of the first step, and Compute() coarse-grained the maps computed from
    the images with the bins of the last step only (different maps, with the same shape). Now the configuration also
    records the coarse-graining of the source maps: twice is the same as once, with the products of the bins.
    Compute() does all the steps again, without the maps of the intermediate steps"""
    data = speckle_stack(n_img=13, shape=(26, 30)).astype(np.float32)
    data[1::2] = 0.7 * data[:12:2] + 0.3 * data[1::2]
    mi = write_mifile(data, px_size=0.5)
    cm = CM.CorrMaps(mi, str(tmp_path / 'cmaps'), lagList=[1, 2, 3, 4], convKernel=gauss_kernel((5, 5), (1.5, 1.5), padding=True),
                     imgRange=[0, 8, 1])
    cm.Compute()
    once = cm.CoarseGrain(str(tmp_path / 'once'), bin_x=4, bin_y=6, bin_t=4, n_threads=1)
    first = cm.CoarseGrain(str(tmp_path / 'first'), bin_x=2, bin_y=3, bin_t=2, n_threads=1)
    cm.CloseMaps()
    out = str(tmp_path / 'twice')
    twice = first.CoarseGrain(out, bin_x=2, bin_y=2, bin_t=2, n_threads=1)
    first.CloseMaps()
    assert twice.outMetaData['px_size'] == once.outMetaData['px_size'] == 2.0
    assert CM._coarsegrain_bins(twice.coarseGrain) == (6, 4)
    assert twice.outMetaData['fps'] == once.outMetaData['fps']
    assert twice.imgRange == once.imgRange == [0, 8, 4] and twice.outputShape == once.outputShape == [2, 4, 7]
    np.testing.assert_allclose(twice.coarseGrain['frame_centers'], once.coarseGrain['frame_centers'])
    np.testing.assert_allclose(twice.coarseGrain['frame_centers'], [1.5, 5.5])
    expected = [np.asarray(m) for m in once.ReadAllCorrMaps()]
    once.CloseMaps()
    for exp, cur in zip(expected, twice.ReadAllCorrMaps()):
        np.testing.assert_allclose(cur, exp, rtol=1e-5, atol=1e-6)
    twice.CloseMaps()
    reloaded = CM.LoadFromConfig(os.path.join(out, 'CorrMapsConfig.ini'))
    assert reloaded.coarseGrain == twice.coarseGrain and reloaded.outMetaData['px_size'] == 2.0
    # Compute() from the images only: the maps of the first steps are removed
    for folder in [cm.outFolder, first.outFolder, out]:
        for fname in os.listdir(folder):
            if fname.startswith('CorrMap_d'):
                os.remove(os.path.join(folder, fname))
    maps = twice.Compute(return_maps=True)
    assert len(maps) == len(expected)
    for exp, cur in zip(expected, maps):
        np.testing.assert_allclose(cur, exp, rtol=1e-5, atol=1e-6)
    twice.CloseMaps()
    assert not [f for f in os.listdir(out) if f.startswith('src_tmp_')]
    assert CM.LoadFromConfig(os.path.join(out, 'CorrMapsConfig.ini')).coarseGrain == twice.coarseGrain


def test_coarsegrained_compute_uses_the_lags_coarse_grained(tmp_path, write_mifile, speckle_stack):
    """Regression: Compute() of coarse-grained maps computed the lags of the CorrMaps object that was coarse-grained
    (source_lags), not those of the files that were coarse-grained (source_lags_used). Here the folder has maps of
    lags 1 to 4 and the CorrMaps object only lists 1 and 2: with bin_tau=2, lags 1-2 and 3-4 give lags 2 and 4"""
    mi = write_mifile(speckle_stack(n_img=10, shape=(16, 18)).astype(np.float32))
    folder = str(tmp_path / 'cmaps')
    kernel = gauss_kernel((5, 5), (1.5, 1.5), padding=True)
    CM.CorrMaps(mi, folder, [1, 2, 3, 4], kernel, imgRange=[0, 6, 1]).Compute()
    cm = CM.CorrMaps(mi, folder, [1, 2], kernel, imgRange=[0, 6, 1])
    out = str(tmp_path / 'cg')
    cg = cm.CoarseGrain(out, bin_x=2, bin_tau=2, n_threads=1)
    cm.CloseMaps()
    assert cg.lagList == [2, 4]
    assert cg.coarseGrain['source_lags'] == [1, 2] and cg.coarseGrain['source_lags_used'] == [1, 2, 3, 4]
    expected = [np.asarray(m) for m in cg.ReadAllCorrMaps()]
    cg.CloseMaps()
    for fname in os.listdir(out):
        if fname.startswith('CorrMap_d'):
            os.remove(os.path.join(out, fname))
    maps = cg.Compute(return_maps=True)
    assert sorted(f for f in os.listdir(out) if f.endswith('.dat')) == ['CorrMap_d0.dat', 'CorrMap_d0002.dat', 'CorrMap_d0004.dat']
    for exp, cur in zip(expected, maps):
        np.testing.assert_allclose(cur, exp, rtol=1e-5)
    cg.CloseMaps()
    assert CM.LoadFromConfig(os.path.join(out, 'CorrMapsConfig.ini')).coarseGrain == cg.coarseGrain


def test_coarsegrained_compute_errors(tmp_path, write_mifile, speckle_stack, monkeypatch):
    """Regression: Compute(trim_endNaNs=True) of coarse-grained maps failed (OSError) after computing the source maps:
    trimmed maps are shorter than their metadata. Now it raises ValueError, as save_tRange. Also, on Windows, an error
    while coarse-graining the source maps was replaced by a PermissionError (the temporary folder could not be removed,
    since the source maps were still open), and the folder of the source maps was left in the output folder"""
    from DSH import MIstack as MIs
    mi = write_mifile(speckle_stack(n_img=6, shape=(16, 16)).astype(np.float32))
    cm = CM.CorrMaps(mi, str(tmp_path / 'cmaps'), [1, 2], gauss_kernel((5, 5), (1.5, 1.5), padding=True))
    cm.Compute()
    out = str(tmp_path / 'cg')
    cg = cm.CoarseGrain(out, bin_x=2, n_threads=1)
    cm.CloseMaps()
    with pytest.raises(ValueError, match='trim_endNaNs'):
        cg.Compute(trim_endNaNs=True)

    def failing_coarse_grain(*args, **kwargs):
        raise RuntimeError('coarse-graining failed')
    monkeypatch.setattr(MIs.MIstack, 'CoarseGrain', failing_coarse_grain)
    with pytest.raises(RuntimeError, match='coarse-graining failed'):
        cg.Compute()
    assert not [f for f in os.listdir(out) if f.startswith('src_tmp_') or f.startswith('cg_tmp_')]
    assert 'failed' in _read_log(out)


@pytest.mark.filterwarnings('ignore:Lag times')
def test_coarsegrained_ratemaps(tmp_path, write_mifile, speckle_stack):
    """RateMaps on coarse-grained maps (6 images apart: lags 1, 2, 4 are not multiples, so delays are one-sided)
    give back the velocities averaged on the bins of 2x2 pixels, and write next to the coarse-grained maps.
    ComputeMultiproc() gives the same maps, and RateMaps.LoadFromConfig() loads the coarse-grained maps back"""
    q, v = 4.25, _known_velocity()
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v, n_img=24, img_step=2)
    cg_folder = str(tmp_path / 'cg')
    cg_maps = cm.CoarseGrain(cg_folder, bin_x=2, bin_t=3, n_threads=1)
    rate_maps = RM.RateMaps(cg_maps, q_value=q)
    assert not rate_maps.UsesBothSigns()
    rmaps = rate_maps.Compute(return_maps=True)
    assert rmaps.shape == (4, 5, 6)
    np.testing.assert_allclose(rmaps, np.broadcast_to(_block_mean(v, 2), rmaps.shape), rtol=0.01)
    assert rate_maps.GetFPS() == pytest.approx(10.0 / 6)
    for fname in ['_rateMap.dat', 'RateMapsConfig.ini']:
        assert os.path.isfile(os.path.join(cg_folder, fname)), fname
    multi = RM.RateMaps(cg_maps, q_value=q).ComputeMultiproc(2, return_maps=True)
    np.testing.assert_array_equal(multi, rmaps)
    reloaded = RM.LoadFromConfig(os.path.join(cg_folder, 'RateMapsConfig.ini'), cg_folder)
    assert reloaded.corr_maps.coarseGrain == cg_maps.coarseGrain
    np.testing.assert_allclose(reloaded.ProcessPixels([2, 3])['rate'], _block_mean(v, 2)[2, 3], rtol=0.01)
