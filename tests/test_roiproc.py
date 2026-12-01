"""Tests for DSH.ROIproc: masks, ROI averages and drift (cross-correlation peak) detection;
analyses run from configuration files."""
import logging
import os

import numpy as np
import pytest

from DSH import Config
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
