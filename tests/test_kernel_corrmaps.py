"""Tests for DSH.Kernel and DSH.CorrMaps (spatially resolved correlation maps),
and for RateMaps.Compute() on correlation maps."""
import os

import numpy as np
import pytest

from DSH import Kernel as K
from DSH import CorrMaps as CM
from DSH import MIfile as MI
from DSH import RateMaps as RM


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


# ---------------------------------------------------------------- RateMaps

def test_ratemaps_recover_known_velocity(tmp_path, write_mifile, speckle_stack):
    """Regression: RateMaps.Compute() (VelMaps.Compute() at the time) with the default method ('lstsq') failed with NumPy 2.5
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
        model = RM.g2m1_parab(v * lag / fps, q)
        np.broadcast_to(model, (n_img,) + shape).astype(np.float32).tofile(
            os.path.join(out, 'CorrMap_d{0:04d}.dat'.format(lag)))
    vel_maps = RM.RateMaps(cm, z_profile='Parabolic', q_value=q)
    vmaps = vel_maps.Compute()
    assert vmaps.shape == (n_img, shape[0] * shape[1])  # [time, pixel], pixels in row-major order
    np.testing.assert_allclose(vmaps.reshape((n_img,) + shape), np.broadcast_to(v, (n_img,) + shape), rtol=0.01)
    # one pixel at a time (this also failed with NumPy 2.5)
    np.testing.assert_allclose(vel_maps.ProcessSinglePixel([5, 7]), v[5, 7], rtol=0.01)


def test_ratemaps_displacements_and_gradients(tmp_path, write_mifile, speckle_stack):
    """Regression: after RateMaps.Compute() (VelMaps.Compute() at the time) (single process, as dsh-corrmaps with n_proc = 1),
    CalcDisplacements() and CalcGradients() failed (OSError: _vMap_metadata.ini, now _rateMap_metadata.ini, not found):
    only AssembleMultiproc() wrote the metadata of the velocity maps as [time, row, column].
    Model correlation maps as in test_ratemaps_recover_known_velocity."""
    fps, q, lags, n_img, shape = 10.0, 4.25, [1, 2, 4], 12, (20, 24)
    rows, cols = np.indices(shape)
    v = 0.1 + 0.005 * rows + 0.002 * cols
    mi = write_mifile(speckle_stack(n_img=n_img, shape=shape).astype(np.float32), fps=fps)
    out = str(tmp_path / 'cmaps')
    cm = CM.CorrMaps(mi, out, lagList=lags, convKernel=gauss_kernel(padding=True))
    cm.Compute()
    for lag in lags:
        model = RM.g2m1_parab(v * lag / fps, q)
        np.broadcast_to(model, (n_img,) + shape).astype(np.float32).tofile(
            os.path.join(out, 'CorrMap_d{0:04d}.dat'.format(lag)))
    vel_maps = RM.RateMaps(cm, z_profile='Parabolic', q_value=q)
    vel_maps.Compute()
    displ = vel_maps.CalcDisplacements()  # sum of v * dt since the first image
    np.testing.assert_allclose(displ, np.arange(1, n_img + 1)[:, None, None] * v / fps, rtol=0.01)
    vel_maps.CalcGradients()
    vmap_meta = os.path.join(out, '_rateMap_metadata.ini')  # gradients have the shape of the velocity maps
    for axis, slope in [(1, 0.005), (2, 0.002)]:  # d/d(row), d/d(column)
        grad = MI.MIfile(os.path.join(out, '_rateMap_grad{0}.dat'.format(axis)), vmap_meta).Read()
        assert grad.shape == (n_img,) + shape
        assert np.mean(grad) == pytest.approx(slope, rel=0.01)
        # single pixels: velocities are recovered within ~0.5%, i.e. 1e-3 on the differences
        np.testing.assert_allclose(grad, slope, atol=1e-3)
    assert os.path.isfile(os.path.join(out, '_displMap_grad1.dat'))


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
    return lambda displ: RM.g2m1_parab(displ, q)


def test_ratemaps_image_step(tmp_path, write_mifile, speckle_stack):
    """Regression: with correlation maps computed every 2 images (imgRange step 2), rates were
    4 times too small (time delays were multiplied by the step squared)."""
    q, v = 4.25, _known_velocity()
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v, img_step=2)
    rmaps = RM.RateMaps(cm, q_value=q).ProcessMultiPixel([[0, 0]], readConsecutive=v.size)
    np.testing.assert_allclose(rmaps, np.broadcast_to(v.reshape(-1, 1), rmaps.shape), rtol=0.01)


@pytest.mark.parametrize('method', ['lstsq', 'linfit', 'lstsq_wint'])
def test_ratemaps_fit_corr_recovers_velocity(tmp_path, write_mifile, speckle_stack, method):
    """fit_corr=True fits correlations with the model, without inverting them into displacements."""
    q, v = 4.25, _known_velocity()
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v)
    rate_maps = RM.RateMaps(cm, z_profile='Parabolic', q_value=q)
    vel, interc, err, mask = rate_maps.ProcessMultiPixel([[0, 0]], readConsecutive=v.size, method=method,
                                                         fit_corr=True, simpleOut=False)
    np.testing.assert_allclose(vel, np.broadcast_to(v.reshape(-1, 1), vel.shape), rtol=1e-4)
    if method != 'lstsq':
        # model data: no displacement at zero delay
        np.testing.assert_allclose(interc, 0, atol=1e-4)
    # same result with Compute(): output [time, pixel], pixels in row-major order
    rmaps = rate_maps.Compute(method=method, fit_corr=True)
    np.testing.assert_allclose(rmaps, np.broadcast_to(v.reshape(1, -1), rmaps.shape), rtol=1e-4)


@pytest.mark.parametrize('beta', [0.6, 1.0, 1.8])
@pytest.mark.parametrize('fit_corr', [False, True])
def test_ratemaps_strexp(tmp_path, write_mifile, speckle_stack, beta, fit_corr):
    """Stretched/compressed exponential decays exp(-(rate*tau)^beta) give back the rate."""
    rate = 0.5 + 10 * _known_velocity()
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack,
                         lambda displ: RM.g2m1_strexp(displ, 1.0, beta=beta), rate)
    rate_maps = RM.RateMaps(cm, z_profile='StrExp', beta=beta)
    res = rate_maps.ProcessMultiPixel([[0, 0]], readConsecutive=rate.size, fit_corr=fit_corr)
    np.testing.assert_allclose(res, np.broadcast_to(rate.reshape(-1, 1), res.shape), rtol=1e-5)


@pytest.mark.parametrize('fit_corr, yrange', [(False, [0.0, 0.2]), (False, [0.1, None]),
                                              (True, [0.5, 0.99]), (True, [None, 0.9])])
def test_ratemaps_fit_yrange(tmp_path, write_mifile, speckle_stack, fit_corr, yrange):
    """fit_yrange restricts the fit to displacements (fit_corr=False) or correlations (fit_corr=True)
    in the given range: the points used in the fits are all in range."""
    # velocities ~0.5-0.8: correlations decay to ~0.4 at the largest lag
    q, v, fps, lags = 4.25, 5 * _known_velocity(), 10.0, (1, 2, 4, 8)
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v, fps=fps, lags=lags)
    vel, _, _, mask = RM.RateMaps(cm, q_value=q).ProcessMultiPixel([[0, 0]], readConsecutive=v.size,
                                                                   method='lstsq', fit_corr=fit_corr,
                                                                   fit_yrange=yrange, simpleOut=False)
    # mask: (pixel, lag, time). Lags: negative (descending), then 0 and positive (ascending)
    lag_values = np.array([-lag for lag in lags[::-1]] + [0] + list(lags))
    displ = np.abs(v.reshape(-1, 1, 1) * lag_values.reshape(1, -1, 1) / fps) * np.ones(mask.shape)
    yvalues = RM.g2m1_parab(displ, q) if fit_corr else displ
    lo = -np.inf if yrange[0] is None else yrange[0]
    hi = np.inf if yrange[1] is None else yrange[1]
    assert mask.any()
    # LUT inversion: displacements are accurate to ~1e-3/q
    tol = 1e-6 if fit_corr else 1e-3
    assert np.all((yvalues[mask] >= lo - tol) & (yvalues[mask] <= hi + tol))
    # model data: where enough data are left, the result does not depend on the range
    # (up to the resolution of the lookup table used to invert correlations, for fit_corr=False)
    ok = np.isfinite(vel)
    assert ok.mean() > 0.5
    np.testing.assert_allclose(vel[ok], np.broadcast_to(v.reshape(-1, 1), vel.shape)[ok],
                               rtol=1e-4 if fit_corr else 0.02)


def test_ratemaps_fit_yrange_empty(tmp_path, write_mifile, speckle_stack):
    """No data in fit_yrange: rates are NaN"""
    q, v = 4.25, _known_velocity(shape=(8, 10))
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v)
    for fit_corr in [False, True]:
        res = RM.RateMaps(cm, q_value=q).ProcessMultiPixel([[0, 0]], readConsecutive=v.size,
                                                           fit_corr=fit_corr, fit_yrange=[2, 3])
        assert np.all(np.isnan(res))


def test_ratemaps_fast_pixels_give_nan(tmp_path, write_mifile, speckle_stack):
    """Regression: pixels decorrelating within the first lag (no correlation above the cutoffs)
    had a rate of 0 with method='lstsq' (the fit only had the zero-lag point). Now they give NaN."""
    q, v = 4.25, np.full((8, 10), 100.0)
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v)
    for method in ['lstsq', 'linfit', 'lstsq_wint', 'mean']:
        for fit_corr in ([False, True] if method != 'mean' else [False]):
            res = RM.RateMaps(cm, q_value=q).ProcessMultiPixel([[0, 0]], readConsecutive=v.size,
                                                               method=method, fit_corr=fit_corr)
            assert np.all(np.isnan(res)), (method, fit_corr)


def test_ratemaps_invalid_options(tmp_path, write_mifile, speckle_stack):
    """Invalid options raise ValueError. A RateMaps that fails to initialize does not close the
    correlation maps it was given."""
    q, v = 4.25, _known_velocity(shape=(8, 10))
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v)
    rate_maps = RM.RateMaps(cm, q_value=q)
    with pytest.raises(ValueError):
        rate_maps.ProcessSinglePixel([0, 0], method='mean', fit_corr=True)
    with pytest.raises(ValueError):
        rate_maps.ProcessSinglePixel([0, 0], method='unknown')
    with pytest.raises(ValueError):
        rate_maps.ProcessSinglePixel([0, 0], fit_yrange=[0.1])
    with pytest.raises(ValueError):
        RM.RateMaps(cm, z_profile='Unknown')
    with pytest.raises(ValueError):
        RM.RateMaps(cm, z_profile='StrExp', beta=0)
    np.testing.assert_allclose(rate_maps.ProcessSinglePixel([1, 2]), v[1, 2], rtol=0.01)


def test_ratemaps_options_exported_and_reloaded(tmp_path, write_mifile, speckle_stack):
    """Compute() exports the model and the fit options to RateMapsConfig.ini, _get_kw_from_config() and
    LoadFromConfig() read them back."""
    from DSH import Config as cf
    beta, rate = 1.5, 0.5 + 10 * _known_velocity(shape=(8, 10))
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack,
                         lambda displ: RM.g2m1_strexp(displ, 1.0, beta=beta), rate)
    RM.RateMaps(cm, z_profile='StrExp', beta=beta).Compute(method='linfit', fit_corr=True, fit_yrange=[None, 0.95])
    config_fname = os.path.join(cm.outFolder, 'RateMapsConfig.ini')
    kw = RM._get_kw_from_config(cf.Config(config_fname))
    assert kw['z_profile'] == 'StrExp' and kw['beta'] == beta
    assert kw['method'] == 'linfit' and kw['fit_corr'] is True and kw['fit_yrange'] == [None, 0.95]
    # Regression: LoadFromConfig() failed on RateMapsConfig.ini (AssertionError: Source dict missing required keys):
    # the file had no configuration of the correlation maps ([kernel], [imgs_metadata], [corrmap_parameters])
    reloaded = RM.LoadFromConfig(config_fname, cm.outFolder)
    assert reloaded.zProfile == 'StrExp' and reloaded.beta == beta and reloaded.corr_maps.lagList == [1, 2, 4]
    np.testing.assert_allclose(reloaded.ProcessSinglePixel([2, 3]), rate[2, 3], rtol=1e-4)
    # Files written before: no [kernel] section, the correlation maps are read from CorrMapsConfig.ini
    old_style = os.path.join(cm.outFolder, 'old_style.ini')
    cf.ExportDict({'ratemap_parameters': {'z_profile': 'StrExp', 'beta': beta}}, old_style)
    reloaded = RM.LoadFromConfig(old_style)
    assert reloaded.beta == beta and reloaded.corr_maps.lagList == [1, 2, 4]


def test_ratemaps_output_names_and_legacy_files(tmp_path, write_mifile, speckle_stack, caplog):
    """Outputs are _rateMap.dat, _rateMap_metadata.ini and RateMapsConfig.ini (sections ratemap_parameters,
    ratemap_metadata). Folders and configuration files written by VelMaps (_vMap.dat, VelMapsConfig.ini,
    velmap_parameters, velmap_metadata) are still read, with a warning."""
    import logging
    import shutil
    from DSH import Config as cf
    q, v = 4.25, _known_velocity(shape=(8, 10))
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v)
    out = cm.outFolder
    rmaps = RM.RateMaps(cm, q_value=q).Compute()
    for fname in ['_rateMap.dat', '_rateMap_metadata.ini', 'RateMapsConfig.ini']:
        assert os.path.isfile(os.path.join(out, fname)), fname
    conf = cf.Config(os.path.join(out, 'RateMapsConfig.ini'))
    assert conf.HasSection('ratemap_parameters') and conf.HasSection('ratemap_metadata')

    # Same folder as VelMaps would have written it
    legacy = str(tmp_path / 'legacy')
    shutil.copytree(out, legacy)
    for new, old in [('_rateMap.dat', '_vMap.dat'), ('_rateMap_metadata.ini', '_vMap_metadata.ini'),
                     ('RateMapsConfig.ini', 'VelMapsConfig.ini')]:
        os.rename(os.path.join(legacy, new), os.path.join(legacy, old))
    legacy_conf = os.path.join(legacy, 'VelMapsConfig.ini')
    text = open(legacy_conf).read().replace('[ratemap_parameters]', '[velmap_parameters]').replace('[ratemap_metadata]', '[velmap_metadata]')
    with open(legacy_conf, 'w') as f:
        f.write(text)
    legacy_cm = CM.LoadFromConfig(os.path.join(legacy, 'CorrMapsConfig.ini'), outFolder=legacy)
    legacy_maps = RM.RateMaps(legacy_cm, q_value=q)
    with caplog.at_level(logging.WARNING, logger='DSH.RateMaps'):
        _, vmap_mifile = legacy_maps.GetMaps()
        np.testing.assert_allclose(vmap_mifile.Read().reshape(rmaps.shape), rmaps)
        np.testing.assert_allclose(legacy_maps.GetMIfile().Read(), rmaps.reshape((-1,) + v.shape))
        kw = RM._get_kw_from_config(cf.Config(legacy_conf))
    assert kw['q_value'] == q
    assert sum('VelMaps' in rec.getMessage() for rec in caplog.records) == 3
    legacy_maps.CloseMaps()


def test_ratemaps_compute_multiproc(tmp_path, write_mifile, speckle_stack):
    """Regression: ComputeMultiproc() failed on Windows (TypeError: cannot pickle 'BufferedReader': the processes
    got the RateMaps object and open output files). Now each process loads its own CorrMaps and RateMaps.
    Results and output files must be the same as with Compute(), also when the pixels are not a multiple of
    the number of processes, and with chunks smaller than the blocks."""
    from DSH import Config as cf
    q, v = 4.25, _known_velocity(shape=(7, 11))
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v)
    out = cm.outFolder
    kw = dict(method='linfit', fit_corr=True, fit_yrange=[None, 0.999])
    single = RM.RateMaps(cm, q_value=q).Compute(**kw)
    single_files = {f: open(os.path.join(out, f), 'rb').read() for f in ['_rateMap.dat', '_rateMap_metadata.ini']}
    for f in single_files:
        os.remove(os.path.join(out, f))

    rate_maps = RM.RateMaps(cm, q_value=q)
    multi = rate_maps.ComputeMultiproc(3, px_per_chunk=10, **kw)
    # read back from the partial files, saved as float32 like the output of Compute()
    np.testing.assert_allclose(multi, single, rtol=1e-6)
    assert open(os.path.join(out, '_rateMap.dat'), 'rb').read() == single_files['_rateMap.dat']
    assert cf.Config(os.path.join(out, '_rateMap_metadata.ini')).Get('MIfile', 'shape', None, int) == [single.shape[0], 7, 11]
    assert cf.Config(os.path.join(out, 'RateMapsConfig.ini')).Get('ratemap_parameters', 'fit_corr', None, bool) is True
    assert not [f for f in os.listdir(out) if f.startswith('_rateMap_0') or f.startswith('RateMapsConfig_')]
    np.testing.assert_allclose(rate_maps.GetMIfile().Read(), np.broadcast_to(v, (single.shape[0],) + v.shape), rtol=1e-4)

    # Two steps, as dsh-corrmaps does: partial files first, assembled later
    assert rate_maps.ComputeMultiproc(2, assemble_after=False, **kw) is None
    assert sorted(f for f in os.listdir(out) if f.startswith('_rateMap_0')) == ['_rateMap_00.dat', '_rateMap_01.dat']
    np.testing.assert_allclose(rate_maps.AssembleMultiproc(), single, rtol=1e-6)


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
    rmaps = rate_maps.Compute()
    assert rmaps.shape == (4, 5 * 6)
    np.testing.assert_allclose(rmaps, np.broadcast_to(_block_mean(v, 2).reshape(1, -1), rmaps.shape), rtol=0.01)
    assert rate_maps.GetFPS() == pytest.approx(10.0 / 6)
    for fname in ['_rateMap.dat', '_rateMap_metadata.ini', 'RateMapsConfig.ini']:
        assert os.path.isfile(os.path.join(cg_folder, fname)), fname
    with pytest.raises(NotImplementedError):
        cg_maps.Compute()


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
    rates = RM.RateMaps(cg_maps, q_value=q).ProcessMultiPixel([[0, 0]], readConsecutive=v.size)
    np.testing.assert_allclose(rates, 0.5 * expected, rtol=0.01)
    for kw in [{'corrmaps_config': os.path.join(cm.outFolder, 'CorrMapsConfig.ini')}, {'img_step': 2}]:
        cg_maps = CM.LoadCoarseGrained(cg_path, **kw)
        assert cg_maps.imgRange[2] == 6
        rates = RM.RateMaps(cg_maps, q_value=q).ProcessMultiPixel([[0, 0]], readConsecutive=v.size)
        np.testing.assert_allclose(rates, expected, rtol=0.01)


def test_ratemaps_without_zero_lag(tmp_path, write_mifile, speckle_stack, caplog):
    """Regression: RateMaps needed the maps of lag 0 (d0). Without them (coarse-grained with excludeIdxs=[0], or
    CorrMaps.Compute(save_autocorr=False)) it took the shortest negative lag as lag 0, and with signed_lags=True its
    correlations (set to 1) were fitted as zero displacement. Coarse-graining lag 0 with other lags (bin_tau>1)
    gives a warning when the maps are loaded"""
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
    vel, _, _, mask = RM.RateMaps(cg_maps, q_value=q).ProcessMultiPixel([[0, 0]], readConsecutive=v.size,
                                                                       simpleOut=False, **kw)
    np.testing.assert_allclose(vel, expected, rtol=0.01)
    assert mask.shape == (v.size, 7, 12)   # lags -4, -2, -1, 0, 1, 2, 4
    os.remove(os.path.join(cm.outFolder, 'CorrMap_d0.dat'))
    rates = RM.RateMaps(cm, q_value=q).ProcessMultiPixel([[0, 0]], readConsecutive=v.size, **kw)
    np.testing.assert_allclose(rates, expected, rtol=0.01)


def test_coarsegrained_multiproc_and_reload(tmp_path, write_mifile, speckle_stack):
    """RateMaps.ComputeMultiproc() on coarse-grained maps: every process loads them from the CorrMapsConfig.ini written
    in outFolder, with their image step (here given with img_step: the source maps are unknown).
    RateMaps.LoadFromConfig() loads them back from RateMapsConfig.ini"""
    from DSH import Config as cf
    q, v = 4.25, _known_velocity(shape=(7, 11))
    cm = _model_corrmaps(tmp_path, write_mifile, speckle_stack, _parab(q), v, n_img=24, img_step=2)
    cg_path = _coarse_grain(cm, str(tmp_path / 'cg'), True, bin_t=3)
    _forget_source(cg_path)
    cg_maps = CM.LoadCoarseGrained(cg_path, img_step=2)
    out = cg_maps.outFolder
    single = RM.RateMaps(cg_maps, q_value=q).Compute()
    multi = RM.RateMaps(cg_maps, q_value=q).ComputeMultiproc(2)
    np.testing.assert_allclose(multi, single, rtol=1e-6)
    np.testing.assert_allclose(multi, np.broadcast_to(v.reshape(1, -1), multi.shape), rtol=0.01)
    # paths relative to outFolder, so that the folder can be moved
    assert cf.Config(os.path.join(out, 'CorrMapsConfig.ini')).Get(CM.COARSEGRAIN_SECTION, 'cg_path') == 'cmaps_cg.dat'
    reloaded = RM.LoadFromConfig(os.path.join(out, 'RateMapsConfig.ini'), out)
    assert isinstance(reloaded.corr_maps, CM.CoarseGrainedCorrMaps)
    assert reloaded.corr_maps.imgRange == [0, 24, 6]
    np.testing.assert_allclose(reloaded.ProcessSinglePixel([2, 3]), v[2, 3], rtol=0.01)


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
