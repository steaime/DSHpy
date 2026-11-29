"""Tests for DSH.ImgFilters (removal of slowly-varying intensity envelopes, e.g. interference fringes)."""
import os

import numpy as np
import pytest

from DSH import Config as cf
from DSH import ImgFilters as IF
from DSH import MIfile as MI


def speckle_movie(n_img, shape, speckle_px, a, rng):
    """Speckle movie with g2-1 = a^(2*lag): the complex field evolves as E(t) = a E(t-1) + sqrt(1-a^2) noise.
    a=1: frozen speckles; a=0: independent speckles."""
    ny, nx = shape
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.fftfreq(nx)[None, :]
    pupil = (fx ** 2 + fy ** 2) <= (0.5 / speckle_px) ** 2
    field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    res = np.empty((n_img,) + tuple(shape))
    for t in range(n_img):
        if t > 0:
            field = a * field + np.sqrt(1 - a ** 2) * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        res[t] = np.abs(np.fft.ifft2(np.fft.fft2(field) * pupil)) ** 2
    return res / res.mean()


def fringe_envelope(n_img, shape, wavelength, amplitude, omega=0.0, angle=20.0):
    """Sinusoidal envelope 1 + amplitude*cos(k.r - omega*t), drifting by omega rad per image."""
    y, x = np.indices(shape)
    th = np.radians(angle)
    phase = 2 * np.pi * (x * np.cos(th) + y * np.sin(th)) / wavelength
    return np.stack([1 + amplitude * np.cos(phase - omega * t) for t in range(n_img)])


def roi_correlation(stack, lags):
    """d0-normalized correlation <I(t)I(t+lag)>/(<I(t)><I(t+lag)>)-1 on the whole frame, averaged over t"""
    m = stack.mean(axis=(1, 2))
    d0 = np.mean((stack ** 2).mean(axis=(1, 2)) / m ** 2 - 1)
    return np.array([np.mean((stack[l:] * stack[:len(stack) - l]).mean(axis=(1, 2)) / (m[l:] * m[:len(m) - l]) - 1) / d0
                     for l in lags])


def interior(shape, margin):
    res = np.zeros(shape, dtype=bool)
    res[margin:-margin, margin:-margin] = True
    return res


# ---------------------------------------------------------------- windows and weights

@pytest.mark.parametrize('img_idx, avg_halfwidth, img_num, expected', [
    (0, 2, 10, (0, 3)), (5, 2, 10, (3, 8)), (9, 2, 10, (7, 10)),
    (1, 2, 10, (0, 4)), (2, 0, 10, (2, 3)), (1, 20, 6, (0, 6))])
def test_averaging_window(img_idx, avg_halfwidth, img_num, expected):
    """Window [i-N, i+N], truncated at the stack ends; constant weights by default"""
    start, end, weights = IF.AveragingWindow(img_idx, avg_halfwidth, img_num)
    assert (start, end) == expected
    np.testing.assert_allclose(weights, 1.0 / (end - start))


def test_averaging_window_gaussian_weights():
    start, end, weights = IF.AveragingWindow(1, 3, 10, avg_sigma=1.5)
    assert (start, end) == (0, 5)
    offsets = np.arange(start, end) - 1
    expected = np.exp(-offsets ** 2 / (2 * 1.5 ** 2))
    np.testing.assert_allclose(weights, expected / expected.sum())
    assert np.argmax(weights) == 1


def test_envelope_of_constant_image_is_constant():
    """Normalized convolution: constant images stay constant up to the edges, also with masks"""
    img = np.full((60, 80), 7.0)
    np.testing.assert_allclose(IF.EstimateEnvelope(img, 4.0), 7.0)
    mask = np.ones(img.shape, dtype=bool)
    mask[20:30, 30:50] = False
    img[~mask] = 1000.0  # masked pixels must be ignored
    np.testing.assert_allclose(IF.EstimateEnvelope(img, 4.0, mask=mask), 7.0)


def test_envelope_undefined_far_from_valid_pixels():
    img = np.full((40, 120), 3.0)
    mask = np.ones(img.shape, dtype=bool)
    mask[:, 60:] = False
    env = IF.EstimateEnvelope(img, 3.0, mask=mask, min_weight=0.05)
    assert np.all(np.isnan(env[:, 80:]))
    np.testing.assert_allclose(env[:, :60], 3.0)


def test_envelope_of_smooth_image_matches_gaussian_attenuation():
    """A sinusoid of wavelength L is attenuated by exp(-2 pi^2 sigma^2 / L^2) by the Gaussian filter"""
    wavelength, sigma = 64.0, 6.0
    F = fringe_envelope(1, (192, 192), wavelength, 0.3)[0]
    env = IF.EstimateEnvelope(F, sigma)
    att = np.exp(-2 * np.pi ** 2 * sigma ** 2 / wavelength ** 2)
    inner = interior(F.shape, int(4 * sigma))
    # discrete, truncated kernel: tiny deviation from the continuous attenuation
    np.testing.assert_allclose(env[inner], 1 + att * (F[inner] - 1), atol=1e-4)


def test_dark_is_subtracted():
    img = np.full((50, 50), 110.0)
    np.testing.assert_allclose(IF.EstimateEnvelope(img, 3.0, dark=100.0), 10.0)


# ---------------------------------------------------------------- single image correction

def test_remove_envelope_flattens_image(rng):
    S = speckle_movie(1, (256, 256), 2.0, 0.0, rng)[0]
    F = fringe_envelope(1, S.shape, 96.0, 0.4)[0]
    img = 50 * S * F
    env = IF.EstimateEnvelope(img, 6.0)
    res = IF.RemoveEnvelope(img, env)

    def block_means(x, b=32):
        return x.reshape(x.shape[0] // b, b, x.shape[1] // b, b).mean(axis=(1, 3))
    raw_rms = np.std(block_means(img)) / np.mean(img)
    corr_rms = np.std(block_means(res)) / np.mean(res)
    assert corr_rms < raw_rms / 4
    assert np.mean(res) == pytest.approx(np.mean(img), rel=0.02)


def test_remove_envelope_with_dark_offset(rng):
    """With dark subtraction, an offset does not change the corrected signal"""
    S = speckle_movie(1, (128, 128), 2.0, 0.0, rng)[0]
    img = 50 * S * fringe_envelope(1, S.shape, 64.0, 0.3)[0]
    ref = IF.RemoveEnvelope(img, IF.EstimateEnvelope(img, 5.0))
    res = IF.RemoveEnvelope(img + 100, IF.EstimateEnvelope(img + 100, 5.0, dark=100), dark=100)
    np.testing.assert_allclose(res - 100, ref, rtol=1e-10, atol=1e-8)


def test_remove_envelope_leaves_masked_pixels_unchanged(rng):
    img = 50 * speckle_movie(1, (100, 100), 2.0, 0.0, rng)[0]
    mask = np.ones(img.shape, dtype=bool)
    mask[40:60, 40:60] = False
    img[~mask] = 255.0
    res = IF.RemoveEnvelope(img, IF.EstimateEnvelope(img, 4.0, mask=mask), mask=mask)
    np.testing.assert_array_equal(res[~mask], 255.0)
    assert np.all(np.isfinite(res))


# ---------------------------------------------------------------- stacks

def test_full_and_fluct_modes(rng):
    """'full' flattens static fringes; 'fluct' removes moving fringes but keeps the static profile"""
    n, shape, wavelength, sigma = 30, (160, 160), 96.0, 8.0
    S = speckle_movie(n, shape, 2.0, 0.0, rng)
    static = fringe_envelope(1, shape, wavelength, 0.3, angle=0.0)[0]
    # moving fringes: exactly two periods in n images, so that their time average vanishes
    moving = fringe_envelope(n, shape, wavelength, 0.2, omega=4 * np.pi / n, angle=90.0)
    stack = 50 * S * static * moving
    inner = interior(shape, 32)

    def rel_envelope(img):
        env = IF.EstimateEnvelope(img, sigma)[inner]
        return env / env.mean()
    expected = rel_envelope(static)
    res = {mode: IF.RemoveEnvelopeStack(stack, sigma, mode=mode) for mode in ['full', 'fluct']}
    # time-averaged profile: removed by 'full', preserved by 'fluct'
    assert np.std(rel_envelope(res['full'].mean(axis=0))) < 0.03
    assert np.std(rel_envelope(res['fluct'].mean(axis=0)) - expected) < 0.03
    # single images: moving fringes are removed by 'fluct'
    raw_dev = np.std(rel_envelope(stack[5]) - expected)
    fluct_dev = np.std(rel_envelope(res['fluct'][5]) - expected)
    assert fluct_dev < 0.5 * raw_dev


def test_correction_removes_spurious_decay(rng):
    """Frozen speckles modulated by drifting fringes: the spurious decay of the ROI correlation is removed"""
    n, shape, wavelength = 60, (192, 192), 64.0
    stack = 50 * speckle_movie(n, shape, 2.0, 1.0, rng) * fringe_envelope(n, shape, wavelength, 0.35, omega=2 * np.pi / 80)
    lags = [0, 10, 20, 40]
    raw = roi_correlation(stack, lags)
    corr = roi_correlation(IF.RemoveEnvelopeStack(stack, wavelength / 15), lags)
    assert raw[-1] < 0.9
    np.testing.assert_allclose(corr, 1.0, atol=0.01)


@pytest.mark.parametrize('avg_sigma', [None, 1.5])
def test_temporal_average_of_envelopes(rng, avg_sigma):
    """Envelope of image t = (spatial average of its own envelope) * (weighted average of normalized envelopes in its window)"""
    n, shape, sigma, avg_halfwidth = 9, (64, 64), 4.0, 2
    stack = 50 * speckle_movie(n, shape, 2.0, 0.0, rng) * fringe_envelope(n, shape, 48.0, 0.3, omega=0.2)
    single = np.stack([IF.EstimateEnvelope(img, sigma) for img in stack])
    norm = single / single.mean(axis=(1, 2), keepdims=True)
    res, env = IF.RemoveEnvelopeStack(stack, sigma, avg_halfwidth=avg_halfwidth, avg_sigma=avg_sigma, return_envelope=True)
    for t in [0, 1, 4, n - 1]:
        start, end, weights = IF.AveragingWindow(t, avg_halfwidth, n, avg_sigma=avg_sigma)
        expected = single[t].mean() * np.tensordot(weights, norm[start:end], axes=1)
        np.testing.assert_allclose(env[t], expected, rtol=1e-5)
        np.testing.assert_allclose(res[t], IF.RemoveEnvelope(stack[t], expected), rtol=1e-5)


@pytest.mark.parametrize('params', [{'mode': 'wrong'}, {'avg_halfwidth': 'wrong'}, {'avg_halfwidth': -1},
                                    {'avg_halfwidth': 1.5}, {'avg_halfwidth': 1, 'avg_sigma': 'wrong'},
                                    {'avg_halfwidth': 1, 'avg_sigma': 0.0}])
def test_invalid_parameters(params):
    stack = np.ones((3, 20, 20))
    with pytest.raises(ValueError):
        IF.RemoveEnvelopeStack(stack, 3.0, **params)


# ---------------------------------------------------------------- calibration of the averaging window

def test_averaging_window_frozen_speckles(rng):
    """Frozen speckles: averaging does not reduce the noise, a single image is best"""
    n, shape = 40, (128, 128)
    stack = 50 * speckle_movie(n, shape, 2.0, 1.0, rng) * fringe_envelope(n, shape, 64.0, 0.3, omega=2 * np.pi / 100)
    avg_halfwidth, avg_sigma, details = IF.EstimateAveragingWindow(stack, 5.0, avg_sigma='auto', max_halfwidth=5, return_details=True)
    assert avg_halfwidth == 0
    assert avg_sigma is None
    np.testing.assert_allclose(details['noise_corr'], 1.0, atol=0.02)


def test_averaging_window_independent_speckles(rng):
    """Independent speckles and static envelope: error ~ s2/(2N+1), and s2 matches the measured structure function"""
    n, shape = 40, (192, 192)
    stack = 50 * speckle_movie(n, shape, 2.0, 0.0, rng) * fringe_envelope(n, shape, 96.0, 0.3)
    avg_halfwidth, avg_sigma, details = IF.EstimateAveragingWindow(stack, 6.0, max_halfwidth=5, return_details=True)
    assert avg_halfwidth >= 2
    assert avg_sigma is None
    np.testing.assert_array_equal(details['halfwidths'], np.arange(6))
    assert details['error'].shape == (6, 1)
    assert details['error'][0, 0] == pytest.approx(details['noise_var'])
    # the spectral estimate of s2 is typically 5-20% low
    assert details['noise_var'] == pytest.approx(np.mean(details['struct_func'][1:]) / 2, rel=0.25)
    np.testing.assert_allclose(details['noise_corr'][1:], 0.0, atol=0.05)
    assert np.all(np.diff(details['error'][:, 0]) < 0)
    assert details['error'][-1, 0] < 0.5 * details['error'][0, 0]


def test_gaussian_weights_for_evolving_envelope(rng):
    """Drifting envelope: at large half width, Gaussian weights give a smaller error than constant weights"""
    n, shape, max_halfwidth = 60, (128, 128), 8
    stack = 50 * speckle_movie(n, shape, 2.0, 0.0, rng) * fringe_envelope(n, shape, 96.0, 0.3, omega=2 * np.pi / 40)
    avg_halfwidth, avg_sigma, details = IF.EstimateAveragingWindow(stack, 6.0, avg_halfwidth=max_halfwidth, avg_sigma='auto',
                                                                   return_details=True)
    assert avg_halfwidth == max_halfwidth
    assert np.isinf(details['avg_sigmas'][-1])
    assert avg_sigma is not None and avg_sigma < max_halfwidth
    assert np.min(details['error'][0, :-1]) < 0.7 * details['error'][0, -1]


def test_auto_averaging(rng):
    n, shape = 30, (96, 96)
    stack = 50 * speckle_movie(n, shape, 2.0, 0.0, rng) * fringe_envelope(n, shape, 64.0, 0.3)
    res = IF.RemoveEnvelopeStack(stack, 4.0, avg_halfwidth='auto', avg_sigma='auto', calib_params={'max_halfwidth': 3})
    assert res.shape == stack.shape
    assert np.all(np.isfinite(res))


# ---------------------------------------------------------------- diagnostics

def test_diagnostics_multiplicative_envelope(rng):
    S = speckle_movie(1, (256, 256), 3.0, 0.0, rng)[0]
    img = 40 * S * fringe_envelope(1, S.shape, 64.0, 0.3, angle=0.0)[0]
    res = IF.EnvelopeDiagnostics(img)
    assert res['speckle_size'] == pytest.approx(3.0, rel=0.25)
    assert res['contrast'] == pytest.approx(1.0, rel=0.15)
    assert res['corr_coeff'] > 0.8
    assert abs(res['additive_offset']) < 0.2 * np.mean(img)
    assert res['envelope_wavelength'] == pytest.approx(64.0, rel=0.1)
    assert res['envelope_rms'] == pytest.approx(0.3 / np.sqrt(2), rel=0.2)
    assert res['suggested_sigma'] == pytest.approx(res['envelope_wavelength'] / 15)


def test_diagnostics_additive_background(rng):
    """An additive background does not scale the speckle fluctuations: std does not follow the mean"""
    S = speckle_movie(1, (256, 256), 3.0, 0.0, rng)[0]
    img = 40 * S + 40 * fringe_envelope(1, S.shape, 128.0, 0.8, angle=0.0)[0]
    res = IF.EnvelopeDiagnostics(img)
    assert res['block_size'] <= 128 / 8
    assert res['corr_coeff'] < 0.5


# ---------------------------------------------------------------- MIfiles

def test_remove_envelope_mi(rng, tmp_path, write_mifile):
    n, shape, sigma = 12, (64, 80), 4.0
    stack = np.rint(np.clip(40 * speckle_movie(n, shape, 2.0, 0.0, rng) * fringe_envelope(n, shape, 48.0, 0.3, omega=0.2), 0, 255))
    mi_in = write_mifile(stack, px_format='B', fps=5.0, px_size=2.0, name='raw')
    out_fname = str(tmp_path / 'corrected.dat')
    out_mi, env_mi = IF.RemoveEnvelopeMI(mi_in, out_fname, sigma, avg_halfwidth=2, avg_sigma=1.5, save_envelope=True, envelope_bin=2)

    # corrected MIfile: same format and shape as the input, same values as RemoveEnvelopeStack (rounded and clipped)
    assert out_mi.DataFormat() == 'B'
    assert list(out_mi.GetShape()) == [n, shape[0], shape[1]]
    assert out_mi.GetFPS() == pytest.approx(5.0)
    expected, env = IF.RemoveEnvelopeStack(stack, sigma, avg_halfwidth=2, avg_sigma=1.5, return_envelope=True)
    np.testing.assert_array_equal(out_mi.Read(closeAfter=True), np.clip(np.rint(expected), 0, 255))
    # MIfile objects only load the MIfile section: read the whole metadata file
    meta = cf.Config(str(tmp_path / 'corrected_metadata.ini'))
    assert meta.Get('EnvelopeCorrection', 'avg_halfwidth', cast_type=int) == 2
    assert meta.Get('EnvelopeCorrection', 'avg_sigma', cast_type=float) == pytest.approx(1.5)
    assert meta.Get('EnvelopeCorrection', 'mode') == 'full'
    assert meta.Get('EnvelopeCorrection', 'clipped_low', cast_type=int) == 0
    assert meta.Get('MIfile', 'endian') in ['<', '>']

    # envelope MIfile: float, coarse-grained
    assert os.path.isfile(str(tmp_path / 'corrected_envelope.dat'))
    assert env_mi.DataFormat() == 'f'
    assert list(env_mi.GetShape()) == [n, shape[0] // 2, shape[1] // 2]
    assert env_mi.GetPixelSize() == pytest.approx(4.0)
    np.testing.assert_allclose(env_mi.Read(closeAfter=True)[4], MI.CoarseGrainFrame(env[4], 2), rtol=1e-5)


def test_remove_envelope_mi_float_output_and_input_protection(rng, tmp_path, write_mifile):
    n, shape = 5, (48, 48)
    stack = 40 * speckle_movie(n, shape, 2.0, 0.0, rng)
    mi_in = write_mifile(stack, px_format='f', name='raw')
    out_mi = IF.RemoveEnvelopeMI(mi_in, str(tmp_path / 'sub' / 'corr.dat'), 4.0, mode='fluct', px_format='d')
    assert out_mi.DataFormat() == 'd'
    np.testing.assert_allclose(out_mi.Read(closeAfter=True), IF.RemoveEnvelopeStack(stack, 4.0, mode='fluct'), rtol=1e-6)
    with pytest.raises(AssertionError):
        IF.RemoveEnvelopeMI(mi_in, mi_in.GetFilename(), 4.0)
