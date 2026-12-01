"""Tests for DSH.Kernel and DSH.CorrMaps (spatially resolved correlation maps),
and for VelMaps.Compute() on correlation maps."""
import os

import numpy as np
import pytest

from DSH import Kernel as K
from DSH import CorrMaps as CM
from DSH import MIfile as MI
from DSH import VelMaps as VM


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


def test_corrmaps_reload_from_disk(cmap_result):
    cm, maps, out = cmap_result
    cm2 = CM.LoadFromConfig(os.path.join(out, 'CorrMapsConfig.ini'), outFolder=out)
    stack = cm2.ReadAllCorrMaps()
    np.testing.assert_allclose(np.asarray(stack[1]), maps[1], equal_nan=True)
    cm2.CloseMaps()


# ---------------------------------------------------------------- VelMaps

def test_velmaps_recover_known_velocity(tmp_path, write_mifile, speckle_stack):
    """Regression: VelMaps.Compute() with the default method ('lstsq') failed with NumPy 2.5
    (ValueError: setting an array element with a sequence).
    The correlation maps are replaced by the model for a parabolic velocity profile, with a
    velocity that varies across the image: the velocity maps must give it back."""
    fps, q, lags, n_img, shape = 10.0, 4.25, [1, 2, 4], 12, (20, 24)
    rows, cols = np.indices(shape)
    v = 0.1 + 0.005 * rows + 0.002 * cols
    mi = write_mifile(speckle_stack(n_img=n_img, shape=shape).astype(np.float32), fps=fps)
    out = str(tmp_path / 'cmaps')
    cm = CM.CorrMaps(mi, out, lagList=lags, convKernel=gauss_kernel(padding=True))
    cm.Compute()
    for lag in lags:
        model = VM.g2m1_parab(v * lag / fps, q)
        np.broadcast_to(model, (n_img,) + shape).astype(np.float32).tofile(
            os.path.join(out, 'CorrMap_d{0:04d}.dat'.format(lag)))
    vel_maps = VM.VelMaps(cm, z_profile='Parabolic', q_value=q)
    vmaps = vel_maps.Compute()
    assert vmaps.shape == (n_img, shape[0] * shape[1])  # [time, pixel], pixels in row-major order
    np.testing.assert_allclose(vmaps.reshape((n_img,) + shape), np.broadcast_to(v, (n_img,) + shape), rtol=0.01)
    # one pixel at a time (this also failed with NumPy 2.5)
    np.testing.assert_allclose(vel_maps.ProcessSinglePixel([5, 7]), v[5, 7], rtol=0.01)


def test_velmaps_displacements_and_gradients(tmp_path, write_mifile, speckle_stack):
    """Regression: after VelMaps.Compute() (single process, as dsh-corrmaps with n_proc = 1),
    CalcDisplacements() and CalcGradients() failed (OSError: _vMap_metadata.ini not found):
    only AssembleMultiproc() wrote the metadata of the velocity maps as [time, row, column].
    Model correlation maps as in test_velmaps_recover_known_velocity."""
    fps, q, lags, n_img, shape = 10.0, 4.25, [1, 2, 4], 12, (20, 24)
    rows, cols = np.indices(shape)
    v = 0.1 + 0.005 * rows + 0.002 * cols
    mi = write_mifile(speckle_stack(n_img=n_img, shape=shape).astype(np.float32), fps=fps)
    out = str(tmp_path / 'cmaps')
    cm = CM.CorrMaps(mi, out, lagList=lags, convKernel=gauss_kernel(padding=True))
    cm.Compute()
    for lag in lags:
        model = VM.g2m1_parab(v * lag / fps, q)
        np.broadcast_to(model, (n_img,) + shape).astype(np.float32).tofile(
            os.path.join(out, 'CorrMap_d{0:04d}.dat'.format(lag)))
    vel_maps = VM.VelMaps(cm, z_profile='Parabolic', q_value=q)
    vel_maps.Compute()
    displ = vel_maps.CalcDisplacements()  # sum of v * dt since the first image
    np.testing.assert_allclose(displ, np.arange(1, n_img + 1)[:, None, None] * v / fps, rtol=0.01)
    vel_maps.CalcGradients()
    vmap_meta = os.path.join(out, '_vMap_metadata.ini')  # gradients have the shape of the velocity maps
    for axis, slope in [(1, 0.005), (2, 0.002)]:  # d/d(row), d/d(column)
        grad = MI.MIfile(os.path.join(out, '_vMap_grad{0}.dat'.format(axis)), vmap_meta).Read()
        assert grad.shape == (n_img,) + shape
        assert np.mean(grad) == pytest.approx(slope, rel=0.01)
        # single pixels: velocities are recovered within ~0.5%, i.e. 1e-3 on the differences
        np.testing.assert_allclose(grad, slope, atol=1e-3)
    assert os.path.isfile(os.path.join(out, '_displMap_grad1.dat'))
