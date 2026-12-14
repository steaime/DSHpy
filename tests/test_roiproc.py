"""Tests for DSH.ROIproc: masks, ROI averages and drift (cross-correlation peak) detection;
analyses run from configuration files."""
import logging
import os
import shutil
import warnings

import numpy as np
import pytest

from DSH import Config
from DSH import CorrModels as CMod
from DSH import MIfile as MI
from DSH import ROIproc as RP
from DSH import SALS
from DSH import SharedFunctions as sf

from conftest import make_speckle


def cartesian_grid(shape):
    rows, cols = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    return [rows, cols]


def test_generate_masks_rectangles():
    grid = cartesian_grid((10, 12))
    # [c0, c1, dc0, dc1] centered coordinates, half-open intervals
    masks = RP.GenerateMasks([[2, 3, 4, 2], [7, 8, 2, 6]], grid)
    assert masks.shape == (2, 10, 12)
    assert masks[0].sum() == 4 * 2
    assert masks[0][0:4, 2:4].all()
    assert masks[1].sum() == 2 * 6


def test_generate_masks_common_mask():
    grid = cartesian_grid((6, 6))
    common = np.zeros((6, 6), dtype=int)
    common[:, :3] = 1
    masks = RP.GenerateMasks([[3, 3, 6, 6]], grid, common_mask=common)
    assert masks[0].sum() == 18


def test_mask_coords_from_boundaries():
    specs = RP.MaskCoordsFromBoundaries([0, 2, 4], [10, 20])
    # 2 intervals along c0 x 1 interval along c1
    np.testing.assert_allclose(specs, [[1, 15, 2, 10], [3, 15, 2, 10]])


def test_roi_average_matches_numpy(rng):
    img = rng.random((10, 12))
    masks = np.zeros((2, 10, 12), dtype=int)
    masks[0, :5] = 1
    masks[1, 5:, 6:] = 1
    int_mask = RP.BinaryToIntegerMask(masks)
    res, norm = RP.ROIAverage(img, int_mask)
    np.testing.assert_allclose(res[0], img[:5].mean())
    np.testing.assert_allclose(res[1], img[5:, 6:].mean())
    np.testing.assert_array_equal(norm, [60, 30])


@pytest.mark.parametrize('shift', [(0, 0), (3, -2), (-4, 5)])
def test_crosscorr_peak_finds_integer_shift(rng, shift):
    """A rigidly translated speckle image: the cross-correlation peak sits at the shift."""
    ref = make_speckle((96, 96), 3.0, rng)
    dy, dx = shift
    img = np.roll(ref, (dy, dx), axis=(0, 1))
    res = RP.FindCrosscorrPeak(img, ref, SearchRange=8)
    xpeak, ypeak = res[0], res[1]
    assert abs(abs(xpeak) - abs(dx)) < 0.3 and abs(abs(ypeak) - abs(dy)) < 0.3
    # sign convention is consistent between the two axes
    if dx != 0 and dy != 0:
        assert np.sign(xpeak) * np.sign(dx) == np.sign(ypeak) * np.sign(dy)


def test_crosscorr_peak_overlap_method(rng):
    """Regression: the 'overlap' subpixel method failed with NumPy 2.5
    (TypeError: only 0-dimensional arrays can be converted to Python scalars)."""
    ref = make_speckle((96, 96), 3.0, rng)
    img = np.roll(ref, (3, -2), axis=(0, 1))
    xpeak, ypeak, _ = RP.FindCrosscorrPeak(img, ref, SearchRange=8, SubpixelMethod='overlap')
    assert xpeak == pytest.approx(-2, abs=0.1)
    assert ypeak == pytest.approx(3, abs=0.1)


# ---------------------------------------------------------------- integer pixels

def test_crosscorr_matrix_uint8_matches_float(rng):
    """Squares and products of uint8 images must not wrap around."""
    ref = np.clip(make_speckle((48, 48), 3.0, rng) * 80, 0, 255)
    img = np.roll(ref, (1, 2), axis=(0, 1))
    res_float = RP.CalcCrosscorrMatrix(img, ref, SearchRange=3)
    res_u8 = RP.CalcCrosscorrMatrix(img.astype(np.uint8), ref.astype(np.uint8), SearchRange=3)
    res_ref = RP.CalcCrosscorrMatrix(np.floor(img), np.floor(ref), SearchRange=3)
    np.testing.assert_allclose(res_u8, res_ref, rtol=1e-10)
    np.testing.assert_allclose(res_u8, res_float, atol=0.05)


def test_roi_average_eval_func_on_uint8():
    img = np.full((4, 4), 200, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=int)
    res, _ = RP.ROIAverage(img, mask, evalFunc=np.square)
    assert res[0] == pytest.approx(40000)


def test_roi_average_warns_on_small_integer_accumulator():
    with pytest.warns(sf.IntegerOverflowWarning):
        RP.ROIAverage(np.ones((4, 4), dtype=np.uint8), np.zeros((4, 4), dtype=int), dtype=np.int16)


@pytest.mark.parametrize('no_buffer', [False, True])
def test_roi_average_product_uint8(write_mifile, rng, no_buffer):
    """<I^2> and <I(t1) I(t2)> from an 8-bit MIfile equal the float computation."""
    data = (rng.random((3, 20, 24)) * 255).astype(np.uint8)
    mi = write_mifile(data, px_format='B')
    masks = np.zeros((2, 20, 24), dtype=bool)
    masks[0, :10] = True
    masks[1, 10:, 12:] = True
    rp = RP.ROIproc(mi, masks)
    sq = rp.ROIaverageProduct(stack1=[0, 1], stack2=[0, 1], no_buffer=no_buffer)
    cross = rp.ROIaverageProduct(stack1=[0, 1], stack2=[1, 2], no_buffer=no_buffer)
    d = data.astype(np.float64)
    for r in range(2):
        np.testing.assert_allclose(sq[0, r], np.mean(d[0][masks[r]] ** 2))
        np.testing.assert_allclose(cross[1, r], np.mean(d[1][masks[r]] * d[2][masks[r]]))


def _roi_test_masks(shape):
    """Annuli (overlapping), a half annulus, a full rectangle, an empty ROI and a ROI containing all others"""
    yy, xx = np.indices(shape)
    r = np.hypot(yy - shape[0] / 2, xx - shape[1] / 2)
    masks = np.zeros((6,) + shape, dtype=np.int8)
    masks[0] = (r >= 3) & (r < 8)
    masks[1] = (r >= 6) & (r < 12)
    masks[2] = (r >= 12) & (r < 16) & (xx > shape[1] / 2)
    masks[3, 3:9, 4:12] = 1
    masks[5] = r < 18
    return masks


def _old_roi_average_product(rp, imgs, stack1, stack2=None):
    """ROI averages as ROIproc.ROIaverageProduct() used to compute them (ROIAverage on bounding boxes)"""
    if stack2 is None:
        cur_stack = imgs[stack1]
    else:
        cur_stack = np.multiply(imgs[stack1], imgs[stack2], dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        return RP.ROIAverage(cur_stack, rp.ROI_masks_crop, boolMask=True, norm=rp.ROI_maskSizes,
                             BoundingBoxes=rp.ROIboundingBoxes)[0]


@pytest.mark.parametrize('dtype, px_format', [(np.uint8, 'B'), (np.float32, 'f')])
@pytest.mark.parametrize('margin', [0, 2])
@pytest.mark.filterwarnings('ignore::DSH.SharedFunctions.IntegerOverflowWarning')
def test_roi_average_product_sparse_matches_roiaverage(write_mifile, rng, dtype, px_format, margin):
    """ROI averages from the sparse weights equal those of ROIAverage on the bounding boxes (overlapping and empty
    ROIs, crop margin), buffered or not, for single images (repeated, unordered), squares, pairs separated by a delay,
    a repeated reference image and arbitrary pairs"""
    shape = (40, 44)
    data = (rng.random((12,) + shape) * 200).astype(dtype)
    rp = RP.ROIproc(write_mifile(data, px_format=px_format), _roi_test_masks(shape), ROImetadata={'box_margin': margin})
    assert rp.ROIweights.shape == (6, int(np.prod(rp.GetCroppedShape())))
    np.testing.assert_allclose(np.asarray(rp.ROIweights.sum(axis=1)).ravel(), [1, 1, 1, 1, 0, 1])
    imgs = rp.ReadMI()
    n = 12
    cases = [(np.arange(n), None), ([3, 3, 0, 7, 3], None), (np.arange(n), np.arange(n)),
             (np.arange(n)[:-4], np.arange(n)[4:]), (np.arange(0, n, 3)[:-1], np.arange(0, n, 3)[1:]),
             ([5] * 8, list(range(4, 12))), ([2, 9, 0, 4], [7, 1, 0, 11])]
    for stack1, stack2 in cases:
        exp = _old_roi_average_product(rp, imgs, stack1, stack2)
        for no_buffer in [False, True]:
            res = rp.ROIaverageProduct(stack1, stack2, no_buffer=no_buffer, imgs=None if no_buffer else imgs)
            assert res.shape == (len(stack1), 6)
            np.testing.assert_allclose(res, exp, rtol=1e-12)
            assert np.all(np.isnan(res[:, 4]))   # empty ROI
    # crop margin changed afterwards: weights follow the new crop
    rp.UpdateBBmargin(margin + 1)
    imgs = rp.ReadMI()
    np.testing.assert_allclose(rp.ROIaverageProduct([1, 2], [3, 4]), _old_roi_average_product(rp, imgs, [1, 2], [3, 4]), rtol=1e-12)
    with pytest.raises(ValueError, match='cropped'):
        rp.ROIaverageProduct([0], imgs=data)


def test_roi_average_product_nans(write_mifile, rng):
    """A NaN pixel in a ROI gives a NaN average for that ROI only (also for overlapping ROIs); a NaN pixel out of
    a ROI, even within its bounding box, does not affect its average"""
    shape = (40, 44)
    data = rng.random((4,) + shape).astype(np.float32)
    masks = _roi_test_masks(shape)
    yy, xx = np.indices(shape)
    in_0_and_5 = np.argwhere(masks[0] & ~masks[1] & masks[5])[0]
    data[1][tuple(in_0_and_5)] = np.nan
    data[2, 20, 22] = np.nan          # image center: in the bounding box of the annuli, but in ROI 5 only
    rp = RP.ROIproc(write_mifile(data), masks)
    for no_buffer in [False, True]:
        res = rp.ROIaverageProduct([0, 1, 2, 3], no_buffer=no_buffer)
        sq = rp.ROIaverageProduct([0, 1, 2, 3], [1, 1, 3, 3], no_buffer=no_buffer)
        for ridx in [0, 1, 2, 3, 5]:
            m = masks[ridx] > 0
            for i in range(4):
                nan_expected = np.isnan(data[i][m]).any()
                assert np.isnan(res[i, ridx]) == nan_expected
                if not nan_expected:
                    np.testing.assert_allclose(res[i, ridx], np.mean(data[i][m].astype(float)), rtol=1e-12)
        assert np.all(np.isnan(sq[:2, [0, 5]])) and not np.any(np.isnan(sq[:2, [1, 2, 3]]))
        assert np.isnan(sq[2, 5]) and not np.any(np.isnan(sq[2, [0, 1, 2, 3]]))


# g2-1 of the empty ROI (all NaN)
@pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')
@pytest.mark.filterwarnings('ignore:Degrees of freedom:RuntimeWarning')
def test_dls_matches_numpy(tmp_path, write_mifile, rng):
    """doDLS() correlations (cI files) equal those computed with numpy from the images and the masks, with all or a subset
    of reference times, buffered or not, with overlapping and empty ROIs; the analysis steps are logged in analysis_log.txt"""
    shape = (40, 44)
    data = (rng.random((15,) + shape) * 4 + 1).astype(np.float32)
    masks = _roi_test_masks(shape)
    proc = RP.ROIproc(write_mifile(data), masks)
    lags = [1, 2, 5]
    avg = np.array([[np.mean(img[m > 0].astype(float)) if m.any() else np.nan for m in masks] for img in data])
    def prod_avg(i, j):
        return np.array([np.mean(data[i][m > 0].astype(float) * data[j][m > 0]) if m.any() else np.nan for m in masks])
    d0 = np.array([prod_avg(i, i) / avg[i] ** 2 - 1 for i in range(15)])
    for tag, kwargs in [('all', dict()), ('nobuf', dict(no_buffer=True)), ('ref', dict(reftimes=[0, 4, 9, 13]))]:
        out = tmp_path / tag
        with np.errstate(invalid='ignore'):
            proc.doDLS(str(out), lagtimes=lags, **kwargs)
        reftimes = kwargs.get('reftimes', range(15))
        for ridx in [0, 1, 2, 3, 5]:
            cI = np.loadtxt(out / 'cI_ROI{0:03d}_e00.dat'.format(ridx), ndmin=2)
            np.testing.assert_array_equal(cI[:, 0], reftimes)
            # Regression: with a subset of reference times, the d0 column held the contrast of the
            # images 0, 1, 2, ... instead of that of the reference times
            np.testing.assert_allclose(cI[:, 2], d0[list(reftimes), ridx], rtol=1e-10)
            for li, lag in enumerate(lags):
                for k, t in enumerate(reftimes):
                    if t + lag < 15:
                        exp = (prod_avg(t, t + lag)[ridx] / (avg[t, ridx] * avg[t + lag, ridx]) - 1) / (0.5 * (d0[t, ridx] + d0[t + lag, ridx]))
                        assert cI[k, 3 + li] == pytest.approx(exp, rel=1e-9, abs=1e-12)
                    else:
                        assert np.isnan(cI[k, 3 + li])
        assert np.all(np.isnan(np.loadtxt(out / 'cI_ROI004_e00.dat', ndmin=2)[:, 2:]))
        steps = [line.split()[2:4] for line in (out / sf.ANALYSIS_LOG_FNAME).read_text(encoding='utf-8').splitlines()]
        assert steps == [['ROIproc.doDLS', 'started'], ['ROIproc.doSLS', 'started'], ['ROIproc.doSLS', 'completed'],
                         ['ROIproc.AverageG2M1', 'started'], ['ROIproc.AverageG2M1', 'completed'], ['ROIproc.doDLS', 'completed']]
        assert (out / proc.out_names['DLS_log']).is_file()


def test_average_g2m1_multi_all_files(tmp_path, monkeypatch):
    """Regression: AverageG2M1_multi() skipped the last len(cI_file_list) % num_threads files"""
    calls = []

    class _SyncProcess():
        """Runs the target when started, in this process"""
        def __init__(self, target, args):
            self.target, self.args = target, args
        def start(self):
            calls.append(self.args[0])
            self.target(*self.args)
        def join(self):
            pass

    monkeypatch.setattr(RP, 'Process', _SyncProcess)
    corr = np.full((2, 6), 0.5)
    files = [_write_cI(tmp_path / 'cI_ROI{0:03d}_e00.dat'.format(i), corr, [1, 2], np.arange(6.0)) for i in range(5)]
    RP.AverageG2M1_multi(files, num_threads=2)
    assert calls == files
    for i in range(5):
        assert (tmp_path / 'g2m1_ROI{0:03d}_e00.dat'.format(i)).is_file()


def test_image_times_from_fps(write_mifile, rng):
    """Regression: without image times, ROIproc computed them as np.arange(0, N/fps, 1/fps),
    which rounding makes one element too long for some N and fps (11 times for 10 images at 3 fps)."""
    mi = write_mifile(rng.random((10, 8, 8)).astype(np.float32), fps=3.0)
    np.testing.assert_allclose(RP.ROIproc(mi, None).imgTimes, np.arange(10) / 3.0)


def test_sals_dls_correlated_speckle(tmp_path, write_mifile, rng):
    """Regression: SALS.doDLS() always failed
    (TypeError: doSLS() got multiple values for keyword argument 'export_config').
    Images I = 0.8*B + 0.2*N_t share the speckle pattern B (N_t independent, contrast 1):
    normalized g2-1 at lags > 0 is 0.8^2 / (0.8^2 + 0.2^2) ~ 0.94."""
    shape = (32, 40)
    base = make_speckle(shape, 3.0, rng)
    data = np.stack([0.8 * base + 0.2 * make_speckle(shape, 3.0, rng) for _ in range(6)]).astype(np.float32)
    mi = write_mifile(data)
    sals = SALS.SALS(mi, [20, 16], [[2, 7, 14], [-3.15, 3.15]])  # 2 annuli
    out = tmp_path / 'dls'
    sals.doDLS(str(out), lagtimes=[1, 2])
    for roi in range(2):
        g2m1 = np.loadtxt(out / 'g2m1_ROI{0:03d}_e00.dat'.format(roi))  # [dt, g2-1]
        np.testing.assert_array_equal(g2m1[:, 0], [0, 1, 2])
        np.testing.assert_allclose(g2m1[1:, 1], 0.94, atol=0.05)
    config = Config.Config(str(out / 'SALSconfig.ini'))
    assert config.Get('General', 'generated_by') == 'SALS.doDLS'
    assert config.Get('SALS', 'ctrPos', None, float) == [20, 16]
    # analysis steps logged with the name of the class
    log = (out / sf.ANALYSIS_LOG_FNAME).read_text(encoding='utf-8')
    for step in ['SALS.doDLS', 'SALS.doSLS', 'SALS.AverageG2M1']:
        assert step in log


def test_subpixel_peak_paraboloid():
    yy, xx = np.mgrid[0:9, 0:9]
    x0, y0 = 4.3, 3.8
    m = -((xx - x0) ** 2 + (yy - y0) ** 2)
    xp, yp, h = RP.FindSubpixelPeak(m, Method='paraboloid')
    assert xp == pytest.approx(x0, abs=1e-6)
    assert yp == pytest.approx(y0, abs=1e-6)


def test_run_from_handwritten_config(tmp_path, monkeypatch, caplog, speckle_stack):
    """Regression: relative paths of a configuration file are relative to its folder, but
    RunFromConfig() resolved out_folder from the working folder; a DLS analysis also logged
    'unknown analysis type'; and image times given as a list (ImgTimes.values) crashed."""
    data, cfg_dir = tmp_path / 'data', tmp_path / 'data' / 'config'
    cfg_dir.mkdir(parents=True)
    images = (speckle_stack(n_img=5, shape=(32, 40)) * 50).clip(0, 255).astype(np.uint8)
    MI.MIfile(str(data / 'images.dat'), {'hdr_len': 0, 'shape': list(images.shape), 'px_format': 'B',
                                         'fps': 1.0, 'px_size': 1.0}).WriteData(images)
    (data / 'images_metadata.ini').write_text(
        '[MIfile]\nhdr_len = 0\nshape = [5, 32, 40]\npx_format = B\nfps = 1.0\npx_size = 1.0\n')
    roi_mask = np.zeros((32, 40), dtype=np.int32)
    roi_mask[:, 20:] = 1  # two ROIs: left and right halves
    roi_mask.tofile(str(cfg_dir / 'roi_mask.raw'))
    (cfg_dir / 'cfg.ini').write_text(
        '[MIfile]\nfilename = ../images.dat\nmetadata_file = ../images_metadata.ini\n'
        '[ROIs]\nmask_file = roi_mask.raw\n'
        '[ImgTimes]\nvalues = [0, 1, 2, 3, 4]\n[ExpTimes]\nvalues = [1]\n'
        '[Analysis]\ntype = DLS\nout_folder = ../../results\n')
    workdir = tmp_path / 'a' / 'b' / 'c'  # deep enough that a wrong ../../results stays in tmp_path
    workdir.mkdir(parents=True)
    monkeypatch.chdir(workdir)
    with caplog.at_level(logging.WARNING, logger='DSH'):
        RP.LoadFromConfig(os.path.join('..', '..', '..', 'data', 'config', 'cfg.ini'), runAnalysis=True,
                          outputSubfolder=None)
    assert (tmp_path / 'results' / 'g2m1_ROI000_e00.dat').is_file()
    assert 'unknown analysis type' not in caplog.text


@pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')
@pytest.mark.filterwarnings('ignore:Degrees of freedom:RuntimeWarning')
def test_load_from_config_relative_filename(tmp_path, monkeypatch, caplog, write_mifile, rng):
    """Regression: LoadFromConfig() of a configuration file given by a relative path warned that its root folder (saved
    as an absolute path) was different from the folder of the file, also when it was the same folder"""
    shape = (40, 44)
    proc = RP.ROIproc(write_mifile((rng.random((6,) + shape) * 4 + 1).astype(np.float32)), _roi_test_masks(shape))
    with np.errstate(invalid='ignore'):
        proc.doDLS(str(tmp_path / 'out'), lagtimes=[1])
    (tmp_path / 'moved').mkdir()
    shutil.copy(str(tmp_path / 'out' / 'ROIprocConfig.ini'), str(tmp_path / 'moved' / 'ROIprocConfig.ini'))
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.WARNING, logger='DSH.ROIproc'):
        RP.LoadFromConfig(os.path.join('out', 'ROIprocConfig.ini'), runAnalysis=False)
    assert 'is different from' not in caplog.text
    # a configuration file in another folder than its root folder: still a warning
    with caplog.at_level(logging.WARNING, logger='DSH.ROIproc'):
        RP.LoadFromConfig(os.path.join('moved', 'ROIprocConfig.ini'), runAnalysis=False)
    assert 'is different from' in caplog.text


# ---------------------------------------------------------------- SLS: background and exposure times

def _sals_stack(write_mifile, name, per_ms, offset, exptimes, laser):
    """Images offset + t_exp * laser * per_ms, for every laser intensity (time) and exposure time"""
    imgs = [offset + te * iin * per_ms for iin in laser for te in exptimes]
    return write_mifile(np.asarray(imgs, dtype=np.float32), name=name)


def test_sls_dark_and_optical_background(tmp_path, write_mifile):
    """Regression: with raw dark and optical backgrounds, doSLS subtracted the dark from the stored optical
    background in place, once more at every (time, ROI): corrections drifted and repeated runs differed.
    Synthetic images: sample = D + t_exp*Iin*(S + O), optical background = D + t_exp*Iin_opt*O, dark = D.
    The corrected intensity must be S, for every time and ROI, and the stored backgrounds unchanged."""
    shape, ctr = (64, 64), [32.0, 32.0]
    exptimes = np.array([0.1, 1.0, 10.0])
    yy, xx = np.indices(shape)
    r = np.hypot(xx - ctr[0], yy - ctr[1])
    S = 200.0 / (1 + (r / 6.0) ** 2)
    O = 20.0 * np.exp(-r / 10.0) + 0.5
    D = 2.0
    laser, laser_opt = np.array([1.0, 0.8, 1.2]), 0.9
    rslices = np.geomspace(3, 30, 5)

    def sals(mi, pd=None):
        return SALS.SALS(mi, centerPos=ctr, ROIslices=[rslices, None], expTimes=exptimes, PDdata=pd)

    truth = sals(_sals_stack(write_mifile, 'truth', S, 0.0, exptimes, [1.0]))
    _, S_true, _, _ = truth.doSLS(str(tmp_path / 'truth'), norm_PDdata=False)
    dark_raw, _, _, _ = sals(_sals_stack(write_mifile, 'dark', 0 * S, D, exptimes, [1.0])).doSLS(
        str(tmp_path / 'dark'), norm_PDdata=False)
    opt_raw, _, _, _ = sals(_sals_stack(write_mifile, 'opt', O, D, exptimes, [laser_opt])).doSLS(
        str(tmp_path / 'opt'), norm_PDdata=False)
    opt_pd = [np.full(len(exptimes), laser_opt), np.full(len(exptimes), 0.5 * laser_opt)]

    sample = sals(_sals_stack(write_mifile, 'sample', S + O, D, exptimes, laser),
                  [np.repeat(laser, len(exptimes)), None])
    sample.LoadBkg({'Dark': {'Iavg_raw': dark_raw}, 'Opt': {'Iavg_raw': opt_raw, 'PDdata': opt_pd}})
    stored = {key: sample.BkgCorr[key]['Iavg_raw'].copy() for key in ['Dark', 'Opt']}
    _, res1, best_idx, _ = sample.doSLS(str(tmp_path / 'run1'))
    _, res2, _, _ = sample.doSLS(str(tmp_path / 'run2'))
    assert len(np.unique(best_idx)) > 1  # different exposure times are used: all background rows are tested
    np.testing.assert_allclose(res1, np.broadcast_to(S_true[0], res1.shape), rtol=1e-6)
    np.testing.assert_array_equal(res1, res2)
    for key in stored:
        np.testing.assert_array_equal(sample.BkgCorr[key]['Iavg_raw'], stored[key])

    # Regression: without PD data for the optical background, norm_PDdata=True (default) gave -inf.
    # Now it is subtracted as measured (here the laser intensity changes, so the result is only close to S)
    sample.LoadBkg({'Dark': {'Iavg_raw': dark_raw}, 'Opt': {'Iavg_raw': opt_raw}})
    _, res3, _, _ = sample.doSLS(str(tmp_path / 'run3'))
    np.testing.assert_allclose(res3, np.broadcast_to(S_true[0], res3.shape), rtol=0.05)


def test_sls_background_pd_one_channel_verbose(tmp_path, write_mifile):
    """Regression: an optical background with photodiode data for the incoming intensity only (PDdata=[Iin, None])
    crashed when exporting the configuration (np.mean(None)), and doSLS(verbose=2) without opt_resc_trans raised
    NameError (cur_trans) in a debug message."""
    shape, ctr = (48, 48), [24.0, 24.0]
    exptimes = np.array([0.1, 1.0, 10.0])
    r = np.hypot(*(np.indices(shape) - np.array(ctr)[::-1, None, None]))
    S, O = 200.0 / (1 + (r / 6.0) ** 2), 20.0 * np.exp(-r / 10.0) + 0.5
    laser, laser_opt = np.array([1.0, 0.8]), 0.9

    def sals(mi, pd=None):
        return SALS.SALS(mi, centerPos=ctr, ROIslices=[np.geomspace(3, 20, 4), None], expTimes=exptimes, PDdata=pd)

    _, S_true, _, _ = sals(_sals_stack(write_mifile, 'truth', S, 0.0, exptimes, [1.0])).doSLS(
        str(tmp_path / 'truth'), norm_PDdata=False)
    opt_raw, _, _, _ = sals(_sals_stack(write_mifile, 'opt', O, 0.0, exptimes, [laser_opt])).doSLS(
        str(tmp_path / 'opt'), norm_PDdata=False)
    sample = sals(_sals_stack(write_mifile, 'sample', S + O, 0.0, exptimes, laser), [np.repeat(laser, len(exptimes)), None])
    sample.LoadBkg({'Opt': {'Iavg_raw': opt_raw, 'PDdata': [np.full(len(exptimes), laser_opt), None]}})
    _, res, _, _ = sample.doSLS(str(tmp_path / 'run'), verbose=2)
    np.testing.assert_allclose(res, np.broadcast_to(S_true[0], res.shape), rtol=1e-6)
    conf = Config.Config(str(tmp_path / 'run' / 'SALSconfig.ini'))
    assert conf.Get('OptBkg', 'PDdata')[0] == pytest.approx(laser_opt)


def test_exposure_time_correction_factor(write_mifile):
    """Regression: GetExptimes() added 0.01 ms whatever the correction factor."""
    mi = write_mifile(np.ones((3, 8, 8), dtype=np.float32))
    proc = RP.ROIproc(mi, None, expTimes=[0.1, 1.0, 10.0])
    np.testing.assert_allclose(proc.GetExptimes(), [0.1, 1.0, 10.0])
    proc.SetExptimeCorrFactor(0.5)
    np.testing.assert_allclose(proc.GetExptimes(), [0.6, 1.5, 10.5])
    assert proc.GetExptimes(exp_idx=0) == pytest.approx(0.6)
    np.testing.assert_allclose(proc.GetExptimes(corr=False), [0.1, 1.0, 10.0])


def test_find_best_exptimes_below_threshold(write_mifile):
    """Regression: up to version 1.2, FindBestExptimes() selected the shortest exposure time exceeding
    MaxSafeAvgIntensity, instead of the longest one not exceeding it"""
    mi = write_mifile(np.ones((3, 8, 8), dtype=np.float32))
    proc = RP.ROIproc(mi, None, expTimes=[0.1, 1.0, 10.0])
    assert proc.MaxSafeAvgIntensity == 30
    # [time, exposure time, ROI]: ROI 0 crosses the threshold, ROI 1 always exceeds it, ROI 2 never does,
    # ROI 3 reaches it exactly
    raw = np.array([[[5, 40, 1, 10], [20, 80, 2, 30], [60, 160, 4, 90]]], dtype=float)
    best, best_idx = proc.FindBestExptimes(raw, normExptime=False)
    np.testing.assert_array_equal(best_idx, [[1, 0, 2, 1]])
    np.testing.assert_array_equal(best, [[20, 40, 4, 30]])
    best, _ = proc.FindBestExptimes(raw)
    np.testing.assert_allclose(best, [[20 / 1.0, 40 / 0.1, 4 / 10.0, 30 / 1.0]])


# ---------------------------------------------------------------- ROI labels

def _three_roi_labels(shape=(10, 12), empty_middle=False):
    masks = np.zeros((3,) + shape, dtype=np.int8)
    masks[0, :5] = 1
    if not empty_middle:
        masks[1, 5:, 6:] = 1
    masks[2, 5:, :3] = 1        # pixels [5:, 3:6] belong to no ROI
    return RP.BinaryToIntegerMask(masks)


def test_roi_eval_one_result_per_roi(rng):
    """Regression: ROIEval looped on range(np.max(labels)), dropping the last ROI (labels are 0-based)."""
    img = rng.random((10, 12))
    labels = _three_roi_labels()
    np.testing.assert_allclose(RP.ROIEval(img, labels, np.mean), RP.ROIAverage(img, labels)[0])
    mins, maxs = RP.ROIEval(img, labels, [np.min, np.max])
    assert len(mins) == 3 and mins[2] == img[5:, :3].min() and maxs[2] == img[5:, :3].max()


def test_roi_eval_empty_roi(rng):
    img = rng.random((10, 12))
    mins = RP.ROIEval(img, _three_roi_labels(empty_middle=True), np.min)
    assert len(mins) == 3 and np.isnan(mins[1]) and mins[2] == img[5:, :3].min()


def test_integer_mask_many_rois():
    """Regression: labels had the dtype of the binary masks (int8 from GenerateMasks): with more than 127 ROIs
    they overflowed (OverflowError), and with exactly 128 ROIAverage found no ROI (int8 127+1 = -128)."""
    for n_roi in [128, 200]:
        masks = np.zeros((n_roi, n_roi, 3), dtype=np.int8)
        for i in range(n_roi):
            masks[i, i] = 1
        labels = RP.BinaryToIntegerMask(masks)
        assert labels.max() == n_roi - 1
        img = np.arange(n_roi, dtype=float)[:, None] * np.ones((1, 3))
        np.testing.assert_allclose(RP.ROIAverage(img, labels)[0], np.arange(n_roi))
        np.testing.assert_allclose(RP.ROIAverage(img, labels.astype(np.int8) if n_roi == 128 else labels)[0][:3], [0, 1, 2])


def test_sals_rois_from_raw_mask():
    """Regression: with a raw integer mask, SALS.GenerateROIs rebuilt annuli from the ranges of radii and angles
    of every ROI, crossing all radius ranges with all angle ranges (3 annuli gave 9 ROIs, with ROIEval dropping
    the last label). Now the ROIs are the labels of the mask."""
    shape, ctr = (40, 40), [20, 20]
    rr = np.hypot(*(np.indices(shape) - np.array(ctr)[::-1, None, None]))
    labels = np.full(shape, -1, dtype=np.int32)
    for i, (r0, r1) in enumerate([(2, 6), (6, 10), (10, 15)]):
        labels[(rr >= r0) & (rr < r1)] = i
    masks, coords = SALS.GenerateROIs(labels, shape, ctr)
    assert len(masks) == 3 and coords.shape == (3, 4)
    for i in range(3):
        np.testing.assert_array_equal(masks[i] > 0, labels == i)
    assert np.all(np.diff(coords[:, 0]) > 0)  # mean radii increase
    pxmask = np.ones(shape, dtype=np.int8)
    pxmask[:, :20] = 0
    masks, _ = SALS.GenerateROIs(labels, shape, ctr, maskRaw=pxmask)
    np.testing.assert_array_equal(masks[1] > 0, (labels == 1) & (pxmask > 0))


# ---------------------------------------------------------------- DLS with several exposure times, negative lags

def _two_exposure_data(rng, n_times=8, shape=(32, 36)):
    """Images of 2 exposure times, interleaved (image 2*t+e): each exposure time has its own static speckle
    pattern with a little noise, so that correlating images of different exposure times gives ~0"""
    patterns = [make_speckle(shape, 3.0, rng) for _ in range(2)]
    data = np.empty((2 * n_times,) + shape, dtype=np.float32)
    for t in range(n_times):
        for e in range(2):
            data[2 * t + e] = 0.9 * patterns[e] + 0.1 * make_speckle(shape, 3.0, rng) + 0.1
    return data


def _center_masks(shape):
    masks = np.zeros((2,) + shape, dtype=np.int8)
    masks[0, 6:16, 6:30] = 1
    masks[1, 16:26, 6:30] = 1
    return masks


@pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')
@pytest.mark.filterwarnings('ignore:Degrees of freedom:RuntimeWarning')
def test_dls_two_exposure_times_reference_subset_and_drift(tmp_path, write_mifile, rng):
    """Regression: with several exposure times, doDLS() with a list of reference times or with drift correction
    correlated the reference images with images of the wrong exposure time and time (time indexes used as image
    indexes), and the time delays of the g2-1 files were computed with the times of all images"""
    n_times, lags = 8, [1, 2, 5]
    data = _two_exposure_data(rng, n_times)
    img_times = np.repeat(np.arange(n_times, dtype=float), 2) + np.tile([0.0, 0.001], n_times)
    proc = RP.ROIproc(write_mifile(data), _center_masks(data.shape[1:]), imgTimes=img_times, expTimes=[1, 2])
    proc.UpdateBBmargin(2)
    runs = [('all', dict()), ('ref', dict(reftimes=np.arange(n_times))), ('drift', dict(drift_corr=2))]
    for tag, kwargs in runs:
        proc.doDLS(str(tmp_path / tag), lagtimes=lags, **kwargs)
    for e in range(2):
        for ridx in range(2):
            fname = 'cI_ROI{0:03d}_e{1:02d}.dat'.format(ridx, e)
            ref = np.loadtxt(tmp_path / 'all' / fname)
            assert np.all(ref[:-1, 3] > 0.9)  # same speckle pattern: correlated
            for tag in ['ref', 'drift']:
                np.testing.assert_allclose(np.loadtxt(tmp_path / tag / fname), ref, rtol=1e-10, equal_nan=True)
            # no drift: the cross-correlation peak is at the origin, within the subpixel noise
            # (images of the other exposure time are uncorrelated: peaks anywhere in the search range)
            for name in ['dx', 'dy']:
                shifts = np.loadtxt(tmp_path / 'drift' / '{0}_ROI{1:03d}_e{2:02d}.dat'.format(name, ridx, e))[:, 2:]
                assert np.all(np.abs(shifts[np.isfinite(shifts)]) < 0.25)
            # time delays of the averaged g2-1: multiples of the time between times (1), not between images (0.5)
            g2m1 = np.loadtxt(tmp_path / 'all' / 'g2m1_ROI{0:03d}_e{1:02d}.dat'.format(ridx, e))
            np.testing.assert_allclose(g2m1[:, 0], [0] + lags, rtol=1e-6)


def test_dls_negative_lags_contrast_once(tmp_path, write_mifile, rng):
    """Regression: with negative lags (include_negative_lags=True), lag 0 was prepended to the list a second time:
    the cI files had the column d0 twice (d0_raw, then d0=1 among the lags). Transposed cI files keep the rows of
    version 1.1: the lags given, without a first lag 0 (with negative lags, the row of lag 0 is 1)"""
    shape = (32, 36)
    data = np.stack([0.8 * make_speckle(shape, 3.0, rng) + 0.2 * make_speckle(shape, 3.0, rng) for _ in range(6)])
    proc = RP.ROIproc(write_mifile(data.astype(np.float32)), _center_masks(shape))
    for tag, lags in [('with0', [-2, -1, 0, 1, 2]), ('without0', [-2, -1, 1, 2])]:
        out = tmp_path / tag
        proc.doDLS(str(out), lagtimes=lags, reftimes=list(range(6)), include_negative_lags=True)
        with open(str(out / 'cI_ROI000_e00.dat'), 'r') as f:
            hdr = f.readline().lstrip('#').split()
        assert hdr == ['idx', 't', 'd0_raw', 'd-2', 'd-1', 'd1', 'd2']
        log = (out / proc.out_names['DLS_log']).read_text(encoding='utf-8')
        assert ('0 lagtime prepended' in log) == (tag == 'without0')
        cI = np.loadtxt(str(out / 'cI_ROI000_e00.dat'))
        # c(t, t-k) = c(t-k, t)
        for k, col_neg, col_pos in [(1, 4, 5), (2, 3, 6)]:
            np.testing.assert_allclose(cI[k:, col_neg], cI[:-k, col_pos], rtol=1e-10)
        out_t = tmp_path / (tag + '_transposed')
        proc.doDLS(str(out_t), lagtimes=lags, reftimes=[0, 2, 4], include_negative_lags=True, save_transposed=True)
        trans = np.loadtxt(str(out_t / 'cI_ROI000_e00.dat'))
        np.testing.assert_array_equal(trans[:, 0], lags)
        col_of_lag = {-2: 3, -1: 4, 1: 5, 2: 6}
        for row in trans:
            expected = np.ones(3) if row[0] == 0 else cI[[0, 2, 4], col_of_lag[int(row[0])]]
            np.testing.assert_allclose(row[1:], expected, rtol=1e-10)
    # without negative lags, no row of lag 0
    out_t = tmp_path / 'all_transposed'
    proc.doDLS(str(out_t), lagtimes='all', reftimes=[0, 2], save_transposed=True)
    np.testing.assert_array_equal(np.loadtxt(str(out_t / 'cI_ROI000_e00.dat'))[:, 0], [1, 2, 3, 4, 5])


@pytest.mark.parametrize('num_rois', [1, 2])
def test_load_iavg_reads_saved_sls(tmp_path, write_mifile, rng, num_rois):
    """Regression: LoadIavg() (used by doSLS(force_calc=False) and doDLS(force_SLS=False)) skipped one time column
    of Iavg.dat and two of exptimes.dat, ignored the number of exposure times and failed with one ROI"""
    data = _two_exposure_data(rng, 6)
    data[1::2] *= 3  # second exposure time: brighter
    proc = RP.ROIproc(write_mifile(data), _center_masks(data.shape[1:])[:num_rois], expTimes=[1, 2])
    out = str(tmp_path / 'sls')
    all_exp, best, best_idx, _ = proc.doSLS(out)
    loaded = proc.LoadIavg(out)
    assert loaded[0].shape == (6, 2, num_rois) and loaded[1].shape == (6, num_rois) and loaded[2].shape == (6, num_rois)
    np.testing.assert_allclose(loaded[0], all_exp, rtol=1e-6)
    np.testing.assert_allclose(loaded[1], best, rtol=1e-6)
    np.testing.assert_array_equal(loaded[2], best_idx)
    reloaded = proc.doSLS(out, force_calc=False)
    np.testing.assert_allclose(reloaded[1], best, rtol=1e-6)


def test_iavg_and_roicoords_headers_match_columns(tmp_path, write_mifile, rng):
    """Regression: with more than 2 ROI coordinates, the header of Iavg.dat named all of them, but only 2 were saved"""
    shape = (32, 36)
    coords = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    proc = RP.ROIproc(write_mifile((rng.random((4,) + shape) + 1).astype(np.float32)), _center_masks(shape),
                      ROImetadata={'coords': coords, 'coord_names': ['x', 'y', 'w']})
    out = tmp_path / 'sls'
    proc.doSLS(str(out))
    for fname in ['Iavg.dat', 'ROIcoords.dat']:
        with open(str(out / fname), 'r') as f:
            hdr = f.readline().lstrip('#').strip().split('\t')
        assert len(hdr) == np.loadtxt(str(out / fname), ndmin=2).shape[1]
    assert open(str(out / 'Iavg.dat')).readline().lstrip('#').split('\t')[:3] == ['x', 'y', 't0.000']


def test_load_from_config_many_rois_and_skiprows(tmp_path, write_mifile, rng):
    """Regression: the coordinates of more than 1000/4 ROIs were exported with '...' (np.array2string) and could not be
    reloaded; the option 'skiprows' of [ImgTimes] (as in the template ROIproc_config.ini) was ignored"""
    shape = (30, 40)
    masks = np.zeros((300,) + shape, dtype=np.int8)
    for i in range(300):
        masks[i, 2 * (i // 20):2 * (i // 20) + 2, 2 * (i % 20):2 * (i % 20) + 2] = 1
    coords = np.column_stack([np.arange(300.0), np.arange(300.0) / 7, np.ones(300), 2 * np.ones(300)])
    proc = RP.ROIproc(write_mifile((rng.random((3,) + shape) + 1).astype(np.float32)), masks,
                      ROImetadata={'coords': coords, 'coord_names': ['a', 'b']})
    proc.ExportConfiguration(str(tmp_path / 'cfg'))
    reloaded = RP.LoadFromConfig(str(tmp_path / 'cfg' / 'ROIprocConfig.ini'), runAnalysis=False)
    assert reloaded.CountROIs() == 300
    np.testing.assert_allclose(reloaded.ROIcoords, coords)
    # image times from a file with a header line that is not a comment
    times_file = tmp_path / 'cfg' / 'times.txt'
    times_file.write_text('time\n0.0\n0.25\n0.75\n')
    config = Config.Config(str(tmp_path / 'cfg' / 'ROIprocConfig.ini'))
    config.Set('ImgTimes', 'file', str(times_file))
    config.Set('ImgTimes', 'usecol', '0')
    config.Set('ImgTimes', 'skiprows', '1')
    config.RemoveOption('ImgTimes', 'skiprow')
    reloaded = RP.LoadFromConfig(config, runAnalysis=False)
    np.testing.assert_allclose(np.ravel(reloaded.imgTimes), [0.0, 0.25, 0.75])


def test_sls_config_labels_and_run_from_config_options(tmp_path, write_mifile, rng):
    """Regression: doSLS() exported its configuration as generated by doDLS(); RunFromConfig() ran SLS analyses
    without their options (norm_PDdata, CorrExptime...) and without the configuration parameters to export"""
    shape = (32, 36)
    proc = RP.ROIproc(write_mifile((rng.random((4,) + shape) + 1).astype(np.float32)), _center_masks(shape))
    out = tmp_path / 'sls'
    proc.doSLS(str(out), CorrExptime=False)
    config = Config.Config(str(out / 'ROIprocConfig.ini'))
    assert config.Get('General', 'generated_by') == 'ROIproc.doSLS'
    proc.RunFromConfig(str(out / 'ROIprocConfig.ini'))
    config = Config.Config(str(out / 'reproc' / 'ROIprocConfig.ini'))
    assert config.Get('General', 'generated_by') == 'ROIproc.RunFromConfig(SLS)'
    assert config.Get('Analysis', 'CorrExptime', None, bool) is False


# ---------------------------------------------------------------- SALS: configuration round trips

def test_sals_raw_mask_and_config_round_trip(tmp_path, write_mifile, rng):
    """Regression: SALS() with a raw mask of ROIs failed; GenerateROIs() did not update the slices exported to the
    configuration; the center was reloaded as integers; the pixel mask was written as int8 (overflow with values
    up to 255); the parameters of q were not reloaded; repr() raised AttributeError"""
    shape, ctr = (32, 40), [20.5, 16.25]
    mi = write_mifile((rng.random((4,) + shape) + 1).astype(np.float32))
    r_map, a_map = sf.PixelCoordGrid(shape, center=ctr, coords='polar')
    labels = np.full(shape, -1, dtype=np.int32)
    labels[(r_map >= 3) & (r_map < 8)] = 0
    labels[(r_map >= 8) & (r_map < 14)] = 1
    px_mask = np.full(shape, 255, dtype=np.uint8)
    px_mask[:, :4] = 0
    sals = SALS.SALS(mi, ctr, labels, maskRaw=px_mask, qCalcParams={'feff': 50.0, 'wavelength': 0.6328})
    assert sals.ROIslices is None and 'rSlices' not in sals.GetSALSparams()
    assert repr(sals).startswith('<SALS object: MIfile') and 'SALS class' in str(sals)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with np.errstate(invalid='ignore'):
            sals.doDLS(str(tmp_path / 'raw'), lagtimes=[1])
    assert not [w for w in caught if issubclass(w.category, sf.IntegerOverflowWarning)]
    reloaded = SALS.LoadFromConfig(str(tmp_path / 'raw' / 'SALSconfig.ini'), runAnalysis=False)
    assert reloaded.centerPos == ctr and reloaded.qCalcParams['feff'] == 50.0
    np.testing.assert_array_equal(reloaded.ROI_masks > 0, sals.ROI_masks > 0)
    # slices: GenerateROIs() updates them
    sals.GenerateROIs([[2, 7, 14], [-3.15, 3.15]])
    assert sals.GetSALSparams()['rSlices'] == [2, 7, 14] and sals.CountROIs() == 2
    sals.doDLS(str(tmp_path / 'slices'), lagtimes=[1])
    reloaded = SALS.LoadFromConfig(str(tmp_path / 'slices' / 'SALSconfig.ini'), runAnalysis=False)
    np.testing.assert_array_equal(reloaded.ROI_masks > 0, sals.ROI_masks > 0)


def test_sals_run_from_config_exports_sals_config(tmp_path, write_mifile, rng):
    """Regression: DLS analyses of SALS run from a configuration file (SALS.LoadFromConfig(runAnalysis=True), as
    dsh-sals) exported their configuration as ROIprocConfig.ini: the name of the file depended on the label
    'generated_by', which RunFromConfig() sets to ROIproc.RunFromConfig(DLS)"""
    mi = write_mifile((rng.random((4, 32, 40)) + 1).astype(np.float32))
    sals = SALS.SALS(mi, [20, 16], [[2, 7, 14], [-3.15, 3.15]])
    sals.doDLS(str(tmp_path / 'dls'), lagtimes=[1])
    for an_type in ['DLS', 'SLS']:
        config = Config.Config(str(tmp_path / 'dls' / 'SALSconfig.ini'))
        config.Set('Analysis', 'type', an_type)
        SALS.LoadFromConfig(config, runAnalysis=True, outputSubfolder=an_type)
        assert not (tmp_path / 'dls' / an_type / 'ROIprocConfig.ini').exists()
        out_config = Config.Config(str(tmp_path / 'dls' / an_type / 'SALSconfig.ini'))
        assert out_config.Get('General', 'generated_by') == 'SALS.RunFromConfig({0})'.format(an_type)
        assert out_config.Get('SALS', 'ctrPos', None, float) == [20, 16]


def test_sals_load_from_config_relative_paths(tmp_path, write_mifile, rng, monkeypatch):
    """Regression: SALS.LoadFromConfig() resolved the relative paths of a configuration file without General.folder
    from the current folder instead of the folder of the configuration file"""
    data = (rng.random((4, 32, 40)) + 1).astype(np.float32)
    write_mifile(data, name='sals_data')
    (tmp_path / 'cfg').mkdir()
    (tmp_path / 'cfg' / 'SALS_hand.ini').write_text('\n'.join([
        '[MIfile]', 'filename = ' + os.path.join('..', 'sals_data.dat'), 'shape = [4, 32, 40]', 'px_format = f',
        'hdr_len = 0', 'fps = 1.0', 'px_size = 1.0',
        '[SALS]', 'ctrpos = [20.5, 16]', 'rslices = [2, 7, 14]', 'aslices = [-3.15, 3.15]', '']))
    (tmp_path / 'elsewhere').mkdir()
    monkeypatch.chdir(tmp_path / 'elsewhere')
    sals = SALS.LoadFromConfig(os.path.join('..', 'cfg', 'SALS_hand.ini'), runAnalysis=False)
    assert sals.centerPos == [20.5, 16.0] and sals.CountROIs() == 2
    sals.MIinput.OpenForReading()
    np.testing.assert_array_equal(sals.MIinput.GetImage(3), data[3])
    sals.MIinput.Close()


def test_sals_raw_mask_sector_across_negative_x_axis():
    """Regression: the angle of a ROI given by a raw mask was the middle of its smallest and largest angle, wrong for
    sectors across the negative x axis (angles close to +pi and -pi): center 0 and width 2pi"""
    shape, ctr = (41, 41), [20, 20]
    r_map, a_map = sf.PixelCoordGrid(shape, center=ctr, coords='polar')
    labels = np.full(shape, -1, dtype=np.int32)
    labels[(r_map > 3) & (r_map < 15) & (np.abs(a_map) > np.pi - 0.3)] = 0
    labels[(r_map > 3) & (r_map < 15) & (np.abs(a_map) < 0.3)] = 1
    masks, coords = SALS.GenerateROIs(labels, shape, ctr)
    assert abs(abs(coords[0, 1]) - np.pi) < 0.05 and 0.4 < coords[0, 3] < 0.65
    assert abs(coords[1, 1]) < 0.05 and 0.4 < coords[1, 3] < 0.65


# --------------------------------------------------------------------------
# Decay rates of cI files: ROIproc.ComputeRates()
# --------------------------------------------------------------------------

def _write_cI(path, corr, lags, times, idx=None, d0=0.8):
    """Correlations [lag, time] saved as a cI file of ROIproc.doDLS(): one line per reference time,
    columns idx, t, d0_raw, then one column per time delay (header d1, d2, ...)"""
    n_t = corr.shape[1]
    idx = np.arange(n_t) if idx is None else np.asarray(idx)
    data = np.column_stack([idx, times, np.full(n_t, d0), corr.T])
    np.savetxt(str(path), data, header='\t'.join(['idx', 't', 'd0_raw'] + ['d{0}'.format(l) for l in lags]),
               delimiter='\t', comments='#')
    return str(path)


CI_LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24]


@pytest.mark.parametrize('corr_model, q, params, rate0', [('strexp', 1.0, None, 0.5), ('strexp', 1.0, {'beta': 1.5}, 0.5),
                                                          ('parabolic', 4.25, None, 0.2)])
def test_compute_rates_slowly_varying_rate(tmp_path, rng, corr_model, q, params, rate0):
    """A rate changing slowly compared with the decay of the correlations is recovered time by time;
    the output file has the columns of the docstring, and corr_rms is the noise of the correlations."""
    fps, noise = 10.0, 0.01
    t = np.arange(400) / fps
    rate = rate0 * (1 + 0.3 * np.sin(t / 6))
    corr = CMod.corr_from_rate(rate, CI_LAGS, 1 / fps, corr_model=corr_model, q=q, params=params)
    corr += rng.normal(0, noise, corr.shape)
    fname = _write_cI(tmp_path / 'cI_ROI003_e01.dat', corr, CI_LAGS, t)
    res = RP.ComputeRates(fname, corr_model=corr_model, q=q, params=params, symm_only=True)
    assert res['fname'] == str(tmp_path / 'rate_ROI003_e01.dat')
    assert np.nanmedian(np.abs(res['rate'] / rate - 1)) < 0.02
    assert np.nanmedian(res['corr_rms']) == pytest.approx(noise, rel=0.3)
    columns = ['idx', 't', 'rate', 'corr_rms', 'offset', 'rate_err', 'offset_err', 'rss', 'num_delays']
    with open(res['fname']) as f:
        assert f.readline().strip('#\n').split('\t') == columns
    saved = np.loadtxt(res['fname'], ndmin=2)
    for i, col in enumerate(columns):
        np.testing.assert_allclose(saved[:, i], res[col])
    # the same as CorrModels.rate_timetrace() on the correlations [lag, time]
    np.testing.assert_allclose(res['rate'], CMod.rate_timetrace(corr, CI_LAGS, times=t, corr_model=corr_model, q=q, params=params,
                                                              symm_only=True))


@pytest.mark.parametrize('mode', ['pixel', 'free'])
def test_compute_rates_fitted_param(tmp_path, rng, mode):
    """Parameters of the model fitted with the rate: their values and errors are saved in columns <name>, <name>_err
    (the same on every line for 'pixel'), and corr_rms uses them"""
    fps, noise, beta = 10.0, 0.005, 1.5
    t = np.arange(300) / fps
    rate = np.full(len(t), 0.5)
    corr = CMod.corr_from_rate(rate, CI_LAGS, 1 / fps, corr_model='strexp', params={'beta': beta})
    corr += rng.normal(0, noise, corr.shape)
    fname = _write_cI(tmp_path / 'cI_ROI000_e00.dat', corr, CI_LAGS, t)
    res = RP.ComputeRates(fname, params={'beta': {'mode': mode, 'bounds': [0.3, 3]}}, fit_corr=True)
    with open(res['fname']) as f:
        assert f.readline().strip('#\n').split('\t')[-2:] == ['beta', 'beta_err']
    assert np.nanmedian(res['beta']) == pytest.approx(beta, rel=0.05)
    assert np.nanmedian(np.abs(res['rate'] / 0.5 - 1)) < 0.03
    assert np.nanmedian(res['corr_rms']) == pytest.approx(noise, rel=0.3)
    if mode == 'pixel':
        assert np.all(res['beta'] == res['beta'][0]) and res['beta_err'][0] < 0.01
    with pytest.raises(ValueError):
        RP.ComputeRates(fname, params={'beta': {'mode': mode}}, regularized=True)


def test_compute_rates_nonuniform_times(tmp_path, rng):
    """Image times of the cI file are used: with two acquisition rates, the rate is right on both;
    the regularized fit, which needs uniform sampling, raises ValueError."""
    t = np.concatenate([np.arange(150) * 0.1, 15 + np.arange(1, 101) * 0.3])
    rate = np.full(len(t), 0.5)
    corr = CMod.corr_from_rate(rate, CI_LAGS, times=t, corr_model='strexp') + rng.normal(0, 0.01, (len(CI_LAGS), len(t)))
    fname = _write_cI(tmp_path / 'cI_ROI000_e00.dat', corr, CI_LAGS, t)
    res = RP.ComputeRates(fname)
    for part in [slice(10, 140), slice(160, -10)]:
        assert np.nanmedian(np.abs(res['rate'][part] / 0.5 - 1)) < 0.03
    with pytest.raises(ValueError, match='evenly spaced times'):
        RP.ComputeRates(fname, regularized=True)


def test_compute_rates_regularized_fast_change(tmp_path, rng):
    """A rate peak faster than the decay of the correlations: the regularized fit recovers it better than the
    time-by-time analysis, and its correlations are closer to the data. Its output has 4 columns."""
    fps = 5.0
    t = np.arange(300) / fps
    rate = 0.2 + 2.0 * np.exp(-0.5 * ((t - 30) / 1.0) ** 2)
    lags = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50]
    corr = CMod.corr_from_rate(rate, lags, 1 / fps, corr_model='strexp') + rng.normal(0, 0.02, (len(lags), len(t)))
    fname = _write_cI(tmp_path / 'cI_ROI000_e00.dat', corr, lags, t)
    qs = RP.ComputeRates(fname, symm_only=True)
    reg = RP.ComputeRates(fname, regularized=True, reg_param=1e-2, save_prefix='rateReg')
    peak = np.abs(t - 30) < 2
    err_qs = np.median(np.abs(qs['rate'][peak] / rate[peak] - 1))
    err_reg = np.median(np.abs(reg['rate'][peak] / rate[peak] - 1))
    assert err_reg < 0.05 and err_reg < err_qs / 2
    assert np.nanmax(reg['corr_rms'][peak]) < np.nanmax(qs['corr_rms'][peak])
    assert reg['fname'] == str(tmp_path / 'rateReg_ROI000_e00.dat')
    assert np.loadtxt(reg['fname']).shape == (len(t), 4)
    assert 'offset' not in reg


def test_compute_rates_ref_step(tmp_path, rng, caplog):
    """cI file with every other reference time: with ref_step=2, delays (in time points) are converted
    into lines of the file, and delays that are not multiples of 2 are left out with a warning."""
    fps, lags = 10.0, [2, 3, 4, 6, 8, 12, 16]
    t = np.arange(400) / fps
    rate = np.full(len(t), 0.8)
    corr = CMod.corr_from_rate(rate, lags, 1 / fps, corr_model='strexp') + rng.normal(0, 0.01, (len(lags), len(t)))
    fname = _write_cI(tmp_path / 'cI_ROI000_e00.dat', corr[:, ::2], lags, t[::2], idx=np.arange(0, len(t), 2))
    with caplog.at_level(logging.WARNING, logger='DSH.ROIproc'):
        res = RP.ComputeRates(fname, ref_step=2)
    assert 'not multiples of ref_step=2' in caplog.text
    assert np.nanmedian(np.abs(res['rate'] / 0.8 - 1)) < 0.02
    keep = [i for i, lag in enumerate(lags) if lag % 2 == 0]
    expected = CMod.rate_timetrace(corr[keep, ::2], [lags[i] // 2 for i in keep], times=t[::2], corr_model='strexp')
    np.testing.assert_allclose(res['rate'], expected)


def test_compute_rates_uneven_reference_times(tmp_path):
    corr = np.full((2, 5), 0.5)
    fname = _write_cI(tmp_path / 'cI_ROI000_e00.dat', corr, [1, 2], np.arange(5.0), idx=[0, 1, 2, 4, 5])
    with pytest.raises(ValueError, match='not evenly spaced'):
        RP.ComputeRates(fname)


def _speckle_field(shape, speckle_px, rng):
    """Complex speckle field (as in conftest.make_speckle, before taking the intensity)"""
    field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(field) * ((fx ** 2 + fy ** 2) <= (0.5 / speckle_px) ** 2))


def test_roiproc_compute_rates_after_dls(tmp_path, write_mifile, rng):
    """End to end: speckle fields decorrelating as E(t) = a E(t-1) + sqrt(1-a^2) N(t) give g2-1 = a^(2 lag),
    a simple exponential with rate -2 ln(a) * fps. doDLS() saves the cI files, ROIproc.ComputeRates() reads them
    and writes one rate file per ROI with this rate."""
    fps, a, shape = 10.0, np.exp(-0.1), (64, 64)
    fields = [_speckle_field(shape, 2.0, rng)]
    for _ in range(59):
        fields.append(a * fields[-1] + np.sqrt(1 - a ** 2) * _speckle_field(shape, 2.0, rng))
    data = np.stack([np.abs(f) ** 2 for f in fields]).astype(np.float32)
    masks = np.zeros((2, 64, 64), dtype=bool)
    masks[0, :32] = True
    masks[1, 32:] = True
    proc = RP.ROIproc(write_mifile(data, fps=fps), masks)
    out = tmp_path / 'dls'
    proc.doDLS(str(out), lagtimes=[1, 2, 3, 4, 6, 8, 12])
    res = proc.ComputeRates(str(out), symm_only=True)
    assert [os.path.basename(r['fname']) for r in res] == ['rate_ROI000_e00.dat', 'rate_ROI001_e00.dat']
    for r in res:
        np.testing.assert_allclose(r['t'], np.arange(60) / fps)
        assert np.nanmedian(r['rate']) == pytest.approx(-2 * np.log(a) * fps, rel=0.1)
