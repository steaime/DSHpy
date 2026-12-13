"""Tests for DSH.RateMaps: rate maps from correlation maps.

Correlation maps are replaced by models with known rates (and parameters), which RateMaps must give back
(fixture model_corrmaps, conftest.py). The fits themselves are tested in test_corrmodels.py."""
import os

import numpy as np
import pytest

from DSH import Config as cf
from DSH import CorrModels as CMod
from DSH import MIfile as MI
from DSH import RateMaps as RM


def known_velocity(shape=(10, 12)):
    rows, cols = np.indices(shape)
    return 0.1 + 0.005 * rows + 0.002 * cols


def parab(q, **values):
    return lambda displ: CMod.g2m1_parab(displ, q, **values)


def strexp(beta, **values):
    return lambda displ: CMod.g2m1_strexp(displ, 1.0, beta=beta, **values)


@pytest.fixture
def rate_corrmaps(model_corrmaps):
    """Factory: CorrMaps with maps model(rate * lag / fps), the same at every time. rate: 2D array (one per pixel)"""
    def _make(model, rate, fps=10.0, **kw):
        return model_corrmaps(lambda lag: model(rate * lag / fps), rate.shape, fps=fps, **kw)
    return _make


def signed_delays(res):
    """Signed time delays (image units) of the rows of res['mask'] (results of ProcessPixels())"""
    return np.where(res['lag_flip'], -1, 1) * np.asarray(res['lags'])


# ---------------------------------------------------------------- rates

def test_recover_known_velocity(rate_corrmaps):
    """Correlation maps of a parabolic velocity profile, with a velocity that varies across the image:
    the rate maps give it back, as [time, row, column]"""
    q, v = 4.25, known_velocity((20, 24))
    rate_maps = RM.RateMaps(rate_corrmaps(parab(q), v), q_value=q)
    rmaps = rate_maps.Compute(return_maps=True)
    assert rmaps.shape == (12, 20, 24) and rmaps.dtype == np.float32
    np.testing.assert_allclose(rmaps, np.broadcast_to(v, rmaps.shape), rtol=1e-3)
    np.testing.assert_allclose(rate_maps.GetMaps('rate').Read(), rmaps)
    # one pixel
    res = rate_maps.ProcessPixels([5, 7])
    assert res['rate'].shape == (1, 12)
    np.testing.assert_allclose(res['rate'], v[5, 7], rtol=1e-3)
    np.testing.assert_array_equal(res['times'], np.arange(12))


def test_outputs_and_configuration(rate_corrmaps, tmp_path):
    """Outputs: maps [time, row, column] of rates, offsets, errors and rss, RateMapsConfig.ini (configuration of the
    correlation maps, ratemap_parameters, ratemap_metadata) and analysis_log.txt. out_folder can be another folder"""
    q, v = 4.25, known_velocity((8, 10))
    cm = rate_corrmaps(parab(q), v)
    out = str(tmp_path / 'rates')
    rate_maps = RM.RateMaps(cm, q_value=q, out_folder=out)
    assert rate_maps.Compute() is None
    for name in ['rate', 'offset', 'rate_err', 'offset_err', 'rss']:
        fname = '_rateMap.dat' if name == 'rate' else '_rateMap_' + name + '.dat'
        assert os.path.isfile(os.path.join(out, fname)), fname
        assert rate_maps.GetMaps(name).Read().shape == (12, 8, 10)
    assert not os.path.isfile(os.path.join(cm.outFolder, '_rateMap.dat'))
    assert not os.path.isfile(os.path.join(out, '_rateMap_metadata.ini'))
    # method 'lstsq': no offset; model data: no residuals
    np.testing.assert_array_equal(rate_maps.GetMaps('offset').Read(), 0)
    assert np.all(np.isnan(rate_maps.GetMaps('offset_err').Read()))
    assert np.nanmax(rate_maps.GetMaps('rss').Read()) < 1e-8
    assert np.nanmax(rate_maps.GetMaps('rate_err').Read() / v) < 1e-3
    with pytest.raises(ValueError):
        rate_maps.GetMaps('d0')    # d0 is fixed: no map

    conf = cf.Config(os.path.join(out, RM.CONFIG_FNAME))
    for section in ['kernel', 'imgs_metadata', 'corrmap_parameters', RM.PARAMS_SECTION, RM.META_SECTION]:
        assert conf.HasSection(section), section
    assert not conf.HasSection(RM.GLOBAL_SECTION)
    assert conf.Get(RM.META_SECTION, 'shape', None, int) == [12, 8, 10]
    assert conf.Get(RM.META_SECTION, 'fps', None, float) == pytest.approx(10.0)
    assert conf.Get(RM.PARAMS_SECTION, 'out_folder') == out
    assert conf.Get(RM.PARAMS_SECTION, 'corr_model') == 'parabolic'
    log = open(os.path.join(out, 'analysis_log.txt')).read()
    assert 'RateMaps.Compute' in log and 'completed' in log


def test_displacements_and_gradients(rate_corrmaps):
    """CalcDisplacements() integrates the rates in time, CalcGradients() differentiates rates and displacements
    (per unit time along axis 0, per unit length along axes 1 and 2)"""
    fps, q, v = 10.0, 4.25, known_velocity((20, 24))
    rate_maps = RM.RateMaps(rate_corrmaps(parab(q), v, fps=fps), q_value=q)
    rate_maps.Compute()
    displ = rate_maps.CalcDisplacements()  # sum of v * dt since the first frame
    np.testing.assert_allclose(displ, np.arange(1, 13)[:, None, None] * v / fps, rtol=1e-3)
    np.testing.assert_allclose(rate_maps.GetMaps('displ').Read(), displ)
    rate_maps.CalcGradients()
    out, meta = rate_maps.outFolder, rate_maps.GetMetadata()
    for axis, slope in [(1, 0.005), (2, 0.002)]:  # d/d(row), d/d(column)
        grad = MI.MIfile(os.path.join(out, '_rateMap_grad{0}.dat'.format(axis)), meta).Read()
        assert grad.shape == (12, 20, 24)
        np.testing.assert_allclose(grad, slope, atol=1e-4)
    # time derivative of the displacements: the velocity (with time step 1/fps)
    np.testing.assert_allclose(MI.MIfile(os.path.join(out, '_displMap_grad0.dat'), meta).Read(),
                               np.broadcast_to(v, displ.shape), rtol=1e-3)
    os.remove(os.path.join(out, '_rateMap_grad2.dat'))
    rate_maps.CalcGradients(axis=1)   # one axis, given as int
    assert not os.path.isfile(os.path.join(out, '_rateMap_grad2.dat'))
    log = open(os.path.join(out, 'analysis_log.txt')).read()
    assert 'RateMaps.CalcDisplacements' in log and 'RateMaps.CalcGradients' in log


def test_gradients_of_maps_coarse_grained_with_bin_y_not_bin_x(rate_corrmaps, tmp_path):
    """Regression: CalcGradients() took the pixel size along x (bin_x times the size of the pixels of the images)
    also along y: with maps coarse-grained with bin_y != bin_x, gradients along y were bin_y/bin_x times too large"""
    q, v = 4.25, known_velocity((24, 24))
    cm = rate_corrmaps(parab(q), v)
    for bin_y, bin_x in [(4, 2), (2, 4)]:
        cg = cm.CoarseGrain(str(tmp_path / 'cg_{0}x{1}'.format(bin_y, bin_x)), bin_x=bin_x, bin_y=bin_y, n_threads=1)
        rate_maps = RM.RateMaps(cg, q_value=q)
        rate_maps.Compute()
        rate_maps.CalcGradients(axis=(1, 2))
        meta = rate_maps.GetMetadata()
        assert meta['px_size'] == bin_x and meta['shape'] == [12, 24 // bin_y, 24 // bin_x]
        for axis, slope in [(1, 0.005), (2, 0.002)]:  # d/d(row), d/d(column), per unit length
            grad = MI.MIfile(os.path.join(cg.outFolder, '_rateMap_grad{0}.dat'.format(axis)), meta).Read()
            np.testing.assert_allclose(grad, slope, atol=1e-4, err_msg='bin_y={0}, bin_x={1}, axis {2}'.format(bin_y, bin_x, axis))
        cg.CloseMaps()
    cm.CloseMaps()


def test_gradients_of_one_frame(rate_corrmaps):
    """Regression: CalcGradients() of rate maps with one frame (t_range) failed (ValueError of numpy.gradient, which
    needs two points), without computing the gradients along the other axes. Now that axis is skipped, with a warning"""
    q, v = 4.25, known_velocity()
    rate_maps = RM.RateMaps(rate_corrmaps(parab(q), v), q_value=q, t_range=[5, 6])
    rate_maps.Compute()
    with pytest.warns(UserWarning, match='only one frame'):
        rate_maps.CalcGradients()
    out, meta = rate_maps.outFolder, rate_maps.GetMetadata()
    assert not os.path.isfile(os.path.join(out, '_rateMap_grad0.dat'))
    np.testing.assert_allclose(MI.MIfile(os.path.join(out, '_rateMap_grad1.dat'), meta).Read(), 0.005, atol=1e-4)
    np.testing.assert_allclose(MI.MIfile(os.path.join(out, '_rateMap_grad2.dat'), meta).Read(), 0.002, atol=1e-4)
    assert 'only one frame' in open(os.path.join(out, 'analysis_log.txt')).read()


def test_t_range(rate_corrmaps):
    """t_range can be a list or a tuple (regression: AttributeError with (start, stop)), and the list given is never
    modified (regression: a stop < 0 was replaced in it). A stop beyond the last frame is the last frame (regression:
    the rates had frames beyond the maps). An empty t_range raises ValueError"""
    q, v = 4.25, known_velocity((6, 8))
    cm = rate_corrmaps(parab(q), v)
    for t_range in [(2, 30, 3), [2, 30, 3], [2, -1, 3]]:
        rate_maps = RM.RateMaps(cm, q_value=q, t_range=t_range)
        res = rate_maps.ProcessPixels([1, 2])
        assert rate_maps.tRange == [2, 12, 3] and rate_maps.GetShape() == [4, 6, 8]
        np.testing.assert_array_equal(res['times'], [2, 5, 8, 11])
        np.testing.assert_allclose(res['rate'], v[1, 2], rtol=1e-3)
    assert t_range == [2, -1, 3]
    assert RM.RateMaps(cm, q_value=q, t_range=(3, 7)).GetShape() == [4, 6, 8]
    for t_range in [[5, 5], [12, 20], [3, 8, 0]]:
        with pytest.raises(ValueError, match='no frames'):
            RM.RateMaps(cm, q_value=q, t_range=t_range).Compute()


def test_process_pixels_beyond_the_maps(rate_corrmaps):
    """Regression: ProcessPixels() with pixels beyond the last one of the maps gave the rates of the first pixels
    of the next frame (or failed reading beyond the end of the file). Now it raises ValueError"""
    q, v = 4.25, known_velocity((6, 8))
    rate_maps = RM.RateMaps(rate_corrmaps(parab(q), v), q_value=q, t_range=[0, 10])
    res = rate_maps.ProcessPixels([5, 6], 2)
    np.testing.assert_allclose(res['rate'], np.broadcast_to(v[5, 6:].reshape(-1, 1), res['rate'].shape), rtol=1e-3)
    for px_loc, num_pixels in [([5, 7], 2), ([0, 0], 49), ([6, 0], 1), ([0, 8], 1), ([-1, 0], 1), ([0, 0], 0)]:
        with pytest.raises(ValueError, match='within the maps'):
            rate_maps.ProcessPixels(px_loc, num_pixels)


def test_image_step(rate_corrmaps):
    """Regression: with correlation maps computed every 2 images (imgRange step 2), rates were
    4 times too small (time delays were multiplied by the step squared).
    Lags multiple of the image step: correlations with earlier and later times are fitted"""
    q, v = 4.25, known_velocity()
    rate_maps = RM.RateMaps(rate_corrmaps(parab(q), v, lags=(2, 4, 8), img_step=2), q_value=q)
    assert rate_maps.UsesBothSigns()
    assert rate_maps.GetFPS() == pytest.approx(5.0)
    res = rate_maps.ProcessPixels([0, 0], v.size)
    assert res['rate'].shape == (v.size, 6)
    np.testing.assert_allclose(res['rate'], np.broadcast_to(v.reshape(-1, 1), res['rate'].shape), rtol=1e-3)
    assert list(signed_delays(res)) == [-8, -4, -2, 0, 2, 4, 8]


def test_lags_not_multiple_of_image_step(rate_corrmaps):
    """Lags that are not multiples of the image step of the maps (here 1 image, with maps every 2 images) have no
    correlations with earlier times: only later times are used, with a warning (symm_only is then ignored)"""
    q, v = 4.25, known_velocity()
    cm = rate_corrmaps(parab(q), v, lags=(1, 2, 4), img_step=2)
    rate_maps = RM.RateMaps(cm, q_value=q, symm_only=True)
    with pytest.warns(UserWarning, match='multiples'):
        assert not rate_maps.UsesBothSigns()
    res = rate_maps.ProcessPixels([0, 0], v.size)
    assert list(signed_delays(res)) == [0, 1, 2, 4]
    np.testing.assert_allclose(res['rate'], np.broadcast_to(v.reshape(-1, 1), res['rate'].shape), rtol=1e-3)
    # both_signs=False: one-sided fits, also with lags multiple of the image step
    res = RM.RateMaps(cm, q_value=q, both_signs=False).ProcessPixels([0, 0], v.size)
    assert not np.any(res['lag_flip'])


@pytest.mark.parametrize('img_step, t_range', [(1, None), (1, [3, 11, 1]), (1, [2, 12, 3]), (2, None), (2, [1, 6, 2])])
def test_correlations_with_both_signs(model_corrmaps, rng, img_step, t_range):
    """Correlations read once and shifted in memory for earlier times (or read again, with a time step) are the same
    as those read by CorrMaps.GetCorrTimetrace(lagFlip='BOTH'). Random correlations, varying in time"""
    shape, n_img, lags = (6, 7), 12, (2, 4, 6)
    n_maps = len(range(0, n_img, img_step))
    cm = model_corrmaps(lambda lag: rng.uniform(0.2, 1.0, (n_maps,) + shape), shape, lags=lags, n_img=n_img, img_step=img_step)
    rate_maps = RM.RateMaps(cm, t_range=t_range)
    corr, read_lags, lag_flip = rate_maps._read_corr([[1, 2], [4, 0]], 5)
    ref, _, ref_lags, ref_flip = cm.GetCorrTimetrace([[1, 2], [4, 0]], zRange=t_range, lagFlip='BOTH', returnCoords=True,
                                                     squeezeResult=False, readConsecutive=5)
    assert list(read_lags) == list(ref_lags) == [6, 4, 2, 0, 2, 4, 6]
    assert list(lag_flip) == list(ref_flip)
    assert corr.dtype == np.float32
    # the zero lag is not read (rate_timetrace() sets it to d0)
    np.testing.assert_array_equal(np.delete(corr, 3, axis=1), np.delete(ref, 3, axis=1))


@pytest.mark.parametrize('method', ['lstsq', 'linfit', 'lstsq_wint'])
def test_fit_corr_recovers_velocity(rate_corrmaps, method):
    """fit_corr=True fits correlations with the model, without inverting them into displacements"""
    q, v = 4.25, known_velocity()
    rate_maps = RM.RateMaps(rate_corrmaps(parab(q), v), q_value=q, method=method, fit_corr=True)
    res = rate_maps.ProcessPixels([0, 0], v.size)
    np.testing.assert_allclose(res['rate'], np.broadcast_to(v.reshape(-1, 1), res['rate'].shape), rtol=1e-4)
    if method != 'lstsq':
        # model data: no displacement at zero delay
        np.testing.assert_allclose(res['offset'], 0, atol=1e-4)
    # same result with Compute()
    rmaps = rate_maps.Compute(return_maps=True)
    np.testing.assert_allclose(rmaps, np.broadcast_to(v, rmaps.shape), rtol=1e-4)


@pytest.mark.parametrize('beta', [0.6, 1.0, 1.8])
@pytest.mark.parametrize('fit_corr', [False, True])
def test_strexp(rate_corrmaps, beta, fit_corr):
    """Stretched/compressed exponential decays exp(-(rate*tau)^beta) give back the rate"""
    rate = 0.5 + 10 * known_velocity()
    rate_maps = RM.RateMaps(rate_corrmaps(strexp(beta), rate), corr_model='strexp', params={'beta': beta}, fit_corr=fit_corr)
    res = rate_maps.ProcessPixels([0, 0], rate.size)
    np.testing.assert_allclose(res['rate'], np.broadcast_to(rate.reshape(-1, 1), res['rate'].shape), rtol=1e-4)


@pytest.mark.parametrize('fit_corr, yrange', [(False, [0.0, 0.2]), (False, [0.1, None]),
                                              (True, [0.5, 0.99]), (True, [None, 0.9])])
def test_fit_yrange(rate_corrmaps, fit_corr, yrange):
    """fit_yrange restricts the fit to displacements (fit_corr=False) or correlations (fit_corr=True)
    in the given range: the points used in the fits are all in range"""
    # velocities ~0.5-0.8: correlations decay to ~0.4 at the largest lag
    q, v, fps = 4.25, 5 * known_velocity(), 10.0
    rate_maps = RM.RateMaps(rate_corrmaps(parab(q), v, fps=fps, lags=(1, 2, 4, 8)), q_value=q,
                            fit_corr=fit_corr, fit_yrange=yrange)
    res = rate_maps.ProcessPixels([0, 0], v.size)
    mask = res['mask']
    displ = np.abs(v.reshape(-1, 1, 1) * signed_delays(res).reshape(1, -1, 1) / fps) * np.ones(mask.shape)
    yvalues = CMod.g2m1_parab(displ, q) if fit_corr else displ
    lo = -np.inf if yrange[0] is None else yrange[0]
    hi = np.inf if yrange[1] is None else yrange[1]
    assert mask.any()
    # correlations are saved as float32
    assert np.all((yvalues[mask] >= lo - 1e-6) & (yvalues[mask] <= hi + 1e-6))
    # model data: where enough data are left, the result does not depend on the range
    ok = np.isfinite(res['rate'])
    assert ok.mean() > 0.5
    np.testing.assert_allclose(res['rate'][ok], np.broadcast_to(v.reshape(-1, 1), ok.shape)[ok], rtol=1e-3)


def test_fit_yrange_empty(rate_corrmaps):
    """No data in fit_yrange: rates are NaN"""
    q, v = 4.25, known_velocity((8, 10))
    cm = rate_corrmaps(parab(q), v)
    for fit_corr in [False, True]:
        res = RM.RateMaps(cm, q_value=q, fit_corr=fit_corr, fit_yrange=[2, 3]).ProcessPixels([0, 0], v.size)
        assert np.all(np.isnan(res['rate']))


def test_fast_pixels_give_nan(rate_corrmaps):
    """Regression: pixels decorrelating within the first lag (no correlation above the cutoffs)
    had a rate of 0 with method='lstsq' (the fit only had the zero-lag point). Now they give NaN"""
    q, v = 4.25, np.full((8, 10), 100.0)
    cm = rate_corrmaps(parab(q), v)
    for method in ['lstsq', 'linfit', 'lstsq_wint', 'mean']:
        for fit_corr in ([False, True] if method != 'mean' else [False]):
            res = RM.RateMaps(cm, q_value=q, method=method, fit_corr=fit_corr).ProcessPixels([0, 0], v.size)
            assert np.all(np.isnan(res['rate'])), (method, fit_corr)


def test_invalid_options(rate_corrmaps):
    """Invalid options raise ValueError in the constructor. A RateMaps that fails to initialize does not close
    the correlation maps it was given"""
    q, v = 4.25, known_velocity((8, 10))
    cm = rate_corrmaps(parab(q), v)
    rate_maps = RM.RateMaps(cm, q_value=q)
    for kw in [{'method': 'mean', 'fit_corr': True}, {'method': 'unknown'}, {'fit_yrange': [0.1]},
               {'corr_model': 'unknown'}, {'corr_model': 'strexp', 'params': {'beta': 0}},
               {'params': {'beta': 1.0}}, {'params': {'d0': {'mode': 'free'}}},
               {'params': {'d0': {'mode': 'pixel', 'value': 2, 'bounds': [0, 1]}}}]:
        with pytest.raises(ValueError):
            RM.RateMaps(cm, **kw)
    np.testing.assert_allclose(rate_maps.ProcessPixels([1, 2])['rate'], v[1, 2], rtol=1e-3)


def test_configuration_reloaded(rate_corrmaps, tmp_path):
    """LoadFromConfig() loads from RateMapsConfig.ini the correlation maps and all the options of the analysis"""
    beta, rate = 1.5, 0.5 + 10 * known_velocity((8, 10))
    cm = rate_corrmaps(strexp(beta, d0=0.99), rate)
    params = {'beta': {'value': 1.2, 'mode': 'pixel', 'bounds': [0.2, 4]}, 'd0': 0.99}
    rate_maps = RM.RateMaps(cm, corr_model='strexp', params=params, t_range=[1, 11, 1], method='linfit', fit_corr=True,
                            fit_yrange=[None, 0.995], mask_opening=3, max_holes=1, max_ram_gb=0.5)
    config_fname = rate_maps.ExportConfiguration()
    reloaded = RM.LoadFromConfig(config_fname)
    assert reloaded.corrModel == rate_maps.corrModel and reloaded.corrModel.name == 'strexp'
    assert reloaded.paramSpecs == rate_maps.paramSpecs
    assert reloaded.paramSpecs['beta'] == {'value': 1.2, 'mode': 'pixel', 'bounds': (0.2, 4.0)}
    for attr in ['qValue', 'tRange', 'outFolder', 'method', 'fitCorr', 'fitYrange', 'maskOpening', 'maxHoles',
                 'bothSigns', 'symmOnly', 'conservativeCutoff', 'maxRamGB', 'globalSample']:
        assert getattr(reloaded, attr) == getattr(rate_maps, attr), attr
    assert reloaded.corr_maps.lagList == [1, 2, 4]
    res, res_reloaded = rate_maps.ProcessPixels([2, 3], 4), reloaded.ProcessPixels([2, 3], 4)
    np.testing.assert_array_equal(res['rate'], res_reloaded['rate'])
    np.testing.assert_allclose(res['params']['beta'], beta, rtol=1e-4)
    # another output folder
    assert RM.LoadFromConfig(config_fname, outFolder=str(tmp_path / 'other')).outFolder == str(tmp_path / 'other')


def test_compute_multiproc(rate_corrmaps):
    """Regression: ComputeMultiproc() failed on Windows (TypeError: cannot pickle 'BufferedReader': the processes
    got the RateMaps object and open output files). Now each process loads its own RateMaps from RateMapsConfig.ini
    and writes its pixels in the output files. The outputs are the same as with Compute(), also when the pixels are not
    a multiple of the number of processes, and with chunks smaller than the blocks"""
    q, v = 4.25, known_velocity((7, 11))
    rate_maps = RM.RateMaps(rate_corrmaps(parab(q), v), q_value=q, method='linfit', fit_corr=True, fit_yrange=[None, 0.999])
    out = rate_maps.outFolder
    names = ['_rateMap.dat', '_rateMap_offset.dat', '_rateMap_rate_err.dat', '_rateMap_offset_err.dat', '_rateMap_rss.dat']
    single = rate_maps.Compute(return_maps=True)
    single_files = {f: open(os.path.join(out, f), 'rb').read() for f in names}
    for f in names:
        os.remove(os.path.join(out, f))
    multi = rate_maps.ComputeMultiproc(3, px_per_chunk=10, return_maps=True)
    np.testing.assert_array_equal(multi, single)
    for f in names:
        assert open(os.path.join(out, f), 'rb').read() == single_files[f], f
    np.testing.assert_allclose(multi, np.broadcast_to(v, multi.shape), rtol=1e-4)
    log = open(os.path.join(out, 'analysis_log.txt')).read()
    assert 'RateMaps.ComputeMultiproc' in log and 'pixels 0 to 25' in log


# ---------------------------------------------------------------- parameters of the model

@pytest.mark.parametrize('fit_corr', [True, False])
def test_param_pixel(rate_corrmaps, fit_corr):
    """d0 with mode 'pixel': one value per pixel, saved in _rateMap_d0.dat [1, row, column], with its errors"""
    q, v = 4.25, 5 * known_velocity((6, 8))
    d0 = 0.8 + 0.02 * np.arange(v.size).reshape(v.shape) / v.size
    cm = rate_corrmaps(lambda displ: CMod.g2m1_parab(displ, q, d0=d0), v, lags=(1, 2, 4, 8))
    rate_maps = RM.RateMaps(cm, q_value=q, params={'d0': {'value': 0.9, 'mode': 'pixel', 'bounds': [0.5, 1.0]}},
                            fit_corr=fit_corr)
    rmaps = rate_maps.Compute(return_maps=True)
    np.testing.assert_allclose(rmaps, np.broadcast_to(v, rmaps.shape), rtol=1e-3)
    d0_maps = rate_maps.GetMaps('d0').Read()
    assert d0_maps.shape == (1,) + v.shape
    np.testing.assert_allclose(d0_maps[0], d0, rtol=1e-4)
    assert rate_maps.GetMaps('d0_err').Read().shape == (1,) + v.shape
    res = rate_maps.ProcessPixels([1, 2], 3)
    np.testing.assert_allclose(res['params']['d0'], d0.reshape(-1)[10:13], rtol=1e-4)


def test_param_global(rate_corrmaps):
    """baseline with mode 'global': estimated on a sample of pixels, then fixed. Its value is saved in RateMapsConfig.ini,
    and read by the processes of ComputeMultiproc() and by LoadFromConfig()"""
    q, v, baseline = 4.25, 5 * known_velocity((8, 10)), 0.05
    cm = rate_corrmaps(parab(q, baseline=baseline), v, lags=(1, 2, 4, 8))
    rate_maps = RM.RateMaps(cm, q_value=q, params={'baseline': {'mode': 'global', 'bounds': [-0.1, 0.2]}}, global_sample=20)
    sample, num = rate_maps._global_sample_pixels()
    assert num == 1 and 12 <= len(sample) <= 30
    rmaps = rate_maps.Compute(return_maps=True)
    assert rate_maps.globalValues['baseline'][0] == pytest.approx(baseline, abs=1e-5)
    np.testing.assert_allclose(rmaps, np.broadcast_to(v, rmaps.shape), rtol=1e-3)
    config_fname = os.path.join(rate_maps.outFolder, RM.CONFIG_FNAME)
    conf = cf.Config(config_fname)
    assert conf.Get(RM.GLOBAL_SECTION, 'baseline', None, float) == pytest.approx(baseline, abs=1e-5)
    assert conf.HasOption(RM.GLOBAL_SECTION, 'baseline_err')
    with pytest.raises(ValueError):
        rate_maps.GetMaps('baseline')   # global: no map
    reloaded = RM.LoadFromConfig(config_fname)
    # {name: (value, error)}: pytest.approx() does not compare nested containers (pytest >= 9.2)
    assert reloaded.globalValues.keys() == rate_maps.globalValues.keys()
    for name, value_err in rate_maps.globalValues.items():
        assert reloaded.globalValues[name] == pytest.approx(value_err)
    rates_file = open(os.path.join(rate_maps.outFolder, '_rateMap.dat'), 'rb').read()
    os.remove(os.path.join(rate_maps.outFolder, '_rateMap.dat'))
    rate_maps.ComputeMultiproc(2)
    assert open(os.path.join(rate_maps.outFolder, '_rateMap.dat'), 'rb').read() == rates_file


def test_param_free(rate_corrmaps):
    """beta with mode 'free': fitted at every pixel and time with the rate, saved in _rateMap_beta.dat [time, row, column]"""
    beta, rate = 1.5, 0.5 + 10 * known_velocity((6, 8))
    rate_maps = RM.RateMaps(rate_corrmaps(strexp(beta), rate), corr_model='strexp', fit_corr=True,
                            params={'beta': {'mode': 'free', 'bounds': [0.3, 3]}})
    rmaps = rate_maps.Compute(return_maps=True)
    np.testing.assert_allclose(rmaps, np.broadcast_to(rate, rmaps.shape), rtol=1e-3)
    beta_maps = rate_maps.GetMaps('beta').Read()
    assert beta_maps.shape == rmaps.shape
    np.testing.assert_allclose(beta_maps, beta, rtol=1e-3)
    assert rate_maps.GetMaps('beta_err').Read().shape == rmaps.shape


def test_without_zero_lag(rate_corrmaps):
    """Regression: RateMaps needed the maps of lag 0 (d0). Without them (CorrMaps.Compute(save_autocorr=False)) it took
    the shortest negative lag as lag 0, and with signed_lags=True its correlations (set to 1) were fitted as zero
    displacement. Now the zero lag is never read"""
    q, v = 4.25, known_velocity()
    cm = rate_corrmaps(parab(q), v)
    os.remove(os.path.join(cm.outFolder, 'CorrMap_d0.dat'))
    res = RM.RateMaps(cm, q_value=q, signed_lags=True, method='linfit').ProcessPixels([0, 0], v.size)
    np.testing.assert_allclose(res['rate'], np.broadcast_to(v.reshape(-1, 1), res['rate'].shape), rtol=1e-3)
    assert list(signed_delays(res)) == [-4, -2, -1, 0, 1, 2, 4]
