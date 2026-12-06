"""Tests for DSH.Kernel and DSH.CorrMaps (spatially resolved correlation maps).
RateMaps on correlation maps: test_ratemaps.py."""
import os

import numpy as np
import pytest

from DSH import Kernel as K
from DSH import CorrMaps as CM
from DSH import MIfile as MI
from DSH import RateMaps as RM
from DSH import DecayRates as DR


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
    return lambda displ: DR.g2m1_parab(displ, q)


# ---------------------------------------------------------------- Coarse-grained correlation maps

def _coarse_grain(cm, out, merge, **kw):
    """Coarse-grains the correlation maps of cm with MIstack.CoarseGrain(): returns the merged file (merge=True)
    or the folder of the coarse-grained maps (merge=False)"""
    cg_path = os.path.join(out, 'cmaps_cg.dat') if merge else out
    cm.GetCorrMaps().CoarseGrain(out_path=cg_path, merge=merge, n_threads=1, **kw)
    cm.CloseMaps()
    return cg_path


def _forget_source(cg_path):
    """Removes source_folder from the metadata of a merged file: as if it was coarse-grained before
    MIstack.CoarseGrain() recorded it"""
    from DSH import Config as cf
    meta_fname = os.path.splitext(cg_path)[0] + '_metadata.ini'
    meta = cf.Config(meta_fname)
    meta.config.remove_option('CoarseGrain', 'source_folder')
    meta.Export(meta_fname)


def _block_mean(arr, b):
    ny, nx = arr.shape[0] // b, arr.shape[1] // b
    return arr[:ny * b, :nx * b].reshape(ny, b, nx, b).mean(axis=(1, 3))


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


@pytest.mark.filterwarnings('ignore:Lag times')
@pytest.mark.parametrize('merge', [True, False])
def test_coarsegrained_ratemaps(tmp_path, write_mifile, speckle_stack, merge):
    """Correlation maps computed every 2 images, coarse-grained with bin_t=3 and loaded with CorrMaps.LoadCoarseGrained(),
    are 6 images apart. RateMaps gives back the velocities (averaged on the bins of 2x2 pixels), and writes its
    output next to the coarse-grained maps"""
    q, v = 4.25, _known_velocity()
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v, n_img=24, img_step=2)
    cg_folder = str(tmp_path / 'cg')
    cg_maps = CM.LoadCoarseGrained(_coarse_grain(cm, cg_folder, merge, bin_x=2, bin_t=3))
    assert isinstance(cg_maps, CM.CorrMaps)
    assert cg_maps.imgRange == [0, 24, 6] and cg_maps.lagList == [1, 2, 4]
    # Configuration of the source maps, found in the source_folder recorded by MIstack.CoarseGrain()
    assert cg_maps.Kernel is not None and cg_maps.imgsMetadata is not None
    rate_maps = RM.RateMaps(cg_maps, q_value=q)
    rmaps = rate_maps.Compute(return_maps=True)
    assert rmaps.shape == (4, 5, 6)
    np.testing.assert_allclose(rmaps, np.broadcast_to(_block_mean(v, 2), rmaps.shape), rtol=0.01)
    assert rate_maps.GetFPS() == pytest.approx(10.0 / 6)
    for fname in ['_rateMap.dat', 'RateMapsConfig.ini']:
        assert os.path.isfile(os.path.join(cg_folder, fname)), fname
    with pytest.raises(NotImplementedError):
        cg_maps.Compute()


@pytest.mark.filterwarnings('ignore:Lag times')
def test_coarsegrained_image_step(tmp_path, write_mifile, speckle_stack, caplog):
    """Files coarse-grained without source_folder: the image step of the source maps comes from corrmaps_config or
    img_step. Without them, 1 is assumed, with a warning (here, time delays are then twice too long)"""
    import logging
    q, v = 4.25, _known_velocity()
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v, n_img=24, img_step=2)
    cg_path = _coarse_grain(cm, str(tmp_path / 'cg'), True, bin_t=3)
    _forget_source(cg_path)
    expected = np.broadcast_to(v.reshape(-1, 1), (v.size, 4))
    with caplog.at_level(logging.WARNING, logger='DSH.CorrMaps'):
        cg_maps = CM.LoadCoarseGrained(cg_path)
    assert 'img_step' in caplog.text
    assert cg_maps.imgRange[2] == 3 and cg_maps.Kernel is None
    rates = RM.RateMaps(cg_maps, q_value=q).ProcessPixels([0, 0], v.size)['rate']
    np.testing.assert_allclose(rates, 0.5 * expected, rtol=0.01)
    for kw in [{'corrmaps_config': os.path.join(cm.outFolder, 'CorrMapsConfig.ini')}, {'img_step': 2}]:
        cg_maps = CM.LoadCoarseGrained(cg_path, **kw)
        assert cg_maps.imgRange[2] == 6
        rates = RM.RateMaps(cg_maps, q_value=q).ProcessPixels([0, 0], v.size)['rate']
        np.testing.assert_allclose(rates, expected, rtol=0.01)


def test_coarsegrained_without_zero_lag(tmp_path, write_mifile, speckle_stack, caplog):
    """Maps coarse-grained without lag 0 (excludeIdxs=[0]) give back the rates. Coarse-graining lag 0 with other lags
    (bin_tau>1) gives a warning when the maps are loaded"""
    import logging
    q, v = 4.25, _known_velocity()
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v)
    expected = np.broadcast_to(v.reshape(-1, 1), (v.size, 12))
    kw = dict(signed_lags=True, method='linfit')
    with caplog.at_level(logging.WARNING, logger='DSH.CorrMaps'):
        CM.LoadCoarseGrained(_coarse_grain(cm, str(tmp_path / 'cg_tau'), True, bin_tau=2))
    assert 'excludeIdxs=[0]' in caplog.text

    cg_maps = CM.LoadCoarseGrained(_coarse_grain(cm, str(tmp_path / 'cg'), True, excludeIdxs=[0]))
    assert cg_maps.GetCorrMaps().IdxList == [1, 2, 4]
    res = RM.RateMaps(cg_maps, q_value=q, **kw).ProcessPixels([0, 0], v.size)
    np.testing.assert_allclose(res['rate'], expected, rtol=0.01)
    assert res['mask'].shape == (v.size, 7, 12)   # lags -4, -2, -1, 0, 1, 2, 4


@pytest.mark.filterwarnings('ignore:Lag times')
def test_coarsegrained_multiproc_and_reload(tmp_path, write_mifile, speckle_stack):
    """RateMaps.ComputeMultiproc() on coarse-grained maps: every process loads them from the RateMapsConfig.ini written
    in outFolder, with their image step (here given with img_step: the source maps are unknown).
    RateMaps.LoadFromConfig() loads them back from RateMapsConfig.ini"""
    from DSH import Config as cf
    q, v = 4.25, _known_velocity(shape=(7, 11))
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v, n_img=24, img_step=2)
    cg_path = _coarse_grain(cm, str(tmp_path / 'cg'), True, bin_t=3)
    _forget_source(cg_path)
    cg_maps = CM.LoadCoarseGrained(cg_path, img_step=2)
    out = cg_maps.outFolder
    single = RM.RateMaps(cg_maps, q_value=q).Compute(return_maps=True)
    multi = RM.RateMaps(cg_maps, q_value=q).ComputeMultiproc(2, return_maps=True)
    np.testing.assert_array_equal(multi, single)
    np.testing.assert_allclose(multi, np.broadcast_to(v, multi.shape), rtol=0.01)
    # paths relative to outFolder, so that the folder can be moved
    assert cf.Config(os.path.join(out, 'RateMapsConfig.ini')).Get(CM.COARSEGRAIN_SECTION, 'cg_path') == 'cmaps_cg.dat'
    reloaded = RM.LoadFromConfig(os.path.join(out, 'RateMapsConfig.ini'), out)
    assert isinstance(reloaded.corr_maps, CM.CoarseGrainedCorrMaps)
    assert reloaded.corr_maps.imgRange == [0, 24, 6]
    np.testing.assert_allclose(reloaded.ProcessPixels([2, 3])['rate'], v[2, 3], rtol=0.01)


@pytest.mark.filterwarnings('ignore:Lag times')
def test_coarsegrained_out_folder(tmp_path, write_mifile, speckle_stack):
    """Maps coarse-grained into the folder of the source correlation maps: their rate maps would overwrite those of
    the source maps (and ComputeMultiproc() would read the source maps), so another outFolder is needed"""
    q, v = 4.25, _known_velocity(shape=(8, 10))
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v)
    cg_path = _coarse_grain(cm, cm.outFolder, True, bin_t=2)
    with pytest.raises(ValueError, match='outFolder'):
        CM.LoadCoarseGrained(cg_path)
    out = str(tmp_path / 'cg_rates')
    RM.RateMaps(CM.LoadCoarseGrained(cg_path, outFolder=out), q_value=q).Compute()
    assert os.path.isfile(os.path.join(out, '_rateMap.dat'))
    assert not os.path.isfile(os.path.join(cm.outFolder, '_rateMap.dat'))
