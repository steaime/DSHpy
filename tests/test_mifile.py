"""Tests for DSH.MIfile: binary multi-image file I/O and coarse-graining."""
import os

import numpy as np
import pytest

from DSH import MIfile as MI
from DSH import SharedFunctions as sf


@pytest.mark.parametrize('px_format, dtype', [('B', np.uint8), ('H', np.uint16),
                                              ('f', np.float32), ('d', np.float64)])
def test_write_read_roundtrip(write_mifile, rng, px_format, dtype):
    data = (rng.random((3, 7, 11)) * 200).astype(dtype)
    mi = write_mifile(data, px_format=px_format)
    assert mi.ImageNumber() == 3
    assert mi.ImageHeight() == 7
    assert mi.ImageWidth() == 11
    np.testing.assert_array_equal(mi.Read(), data)


def test_get_image_and_crop(write_mifile, rng):
    data = rng.random((4, 10, 12)).astype(np.float32)
    mi = write_mifile(data)
    mi.OpenForReading()
    np.testing.assert_array_equal(mi.GetImage(2), data[2])
    # ROI convention: [topleftx, toplefty, width, height]
    roi = [3, 2, 5, 4]
    np.testing.assert_array_equal(mi.GetImage(1, cropROI=roi), data[1, 2:6, 3:8])
    np.testing.assert_array_equal(mi.Read(zRange=[1, 4, 2], cropROI=roi), data[1:4:2, 2:6, 3:8])


def test_get_image_negative_index(write_mifile, rng):
    """Regression: -N (the Nth last image) failed with NumPy 2
    (OverflowError: Python integer -1 out of bounds for uint64)."""
    data = rng.random((4, 10, 12)).astype(np.float32)
    mi = write_mifile(data)
    mi.OpenForReading()
    np.testing.assert_array_equal(mi.GetImage(-1), data[-1])
    np.testing.assert_array_equal(mi.GetImage(-3, cropROI=[3, 2, 5, 4]), data[-3, 2:6, 3:8])


def test_get_timetraces(write_mifile, rng):
    """Regression: reading one pixel per image failed with NumPy 2.5
    (ValueError: setting an array element with a sequence)."""
    data = rng.random((5, 6, 7)).astype(np.float32)
    mi = write_mifile(data)
    mi.OpenForReading()
    np.testing.assert_array_equal(mi.GetTimetraces([2, 3]), data[:, 2, 3])
    np.testing.assert_array_equal(mi.GetTimetraces([[2, 3], [4, 1]]), data[:, [2, 4], [3, 1]].T)
    np.testing.assert_array_equal(mi.GetTimetraces([2, 3], zRange=[1, 4, 2]), data[1:4:2, 2, 3])


def test_z_average(write_mifile, rng):
    data = rng.random((5, 6, 6)).astype(np.float32)
    mi = write_mifile(data)
    np.testing.assert_allclose(mi.zAverage(), data.mean(axis=0), rtol=1e-6)


def test_header_and_gap_bytes(tmp_path, rng):
    """Files with a header and gaps between frames are read correctly."""
    data = (rng.random((3, 4, 5)) * 255).astype(np.uint8)
    hdr, gap = 16, 8
    fname = tmp_path / 'hdr.dat'
    with open(fname, 'wb') as f:
        f.write(b'\x00' * hdr)
        for img in data:
            f.write(img.tobytes())
            f.write(b'\xff' * gap)
    meta = {'hdr_len': hdr, 'gap_bytes': gap, 'shape': list(data.shape), 'px_format': 'B'}
    mi = MI.MIfile(str(fname), meta)
    mi.OpenForReading()
    for i in range(3):
        np.testing.assert_array_equal(mi.GetImage(i), data[i])
    mi.Close()


def test_metadata_from_ini(repo_test_data):
    mi = MI.MIfile(os.path.join(repo_test_data, 'MIfile.dat'),
                   os.path.join(repo_test_data, 'metadata.ini'))
    mi.OpenForReading()
    assert list(mi.GetShape()) == [2, 200, 300]
    assert mi.GetFPS() == 10
    img = mi.GetImage(0)
    assert img.shape == (200, 300)
    assert img.dtype == np.uint8
    mi.Close()


# ---------------------------------------------------------------- native pixel types

@pytest.mark.parametrize('px_format, dtype', [('B', np.uint8), ('b', np.int8), ('H', np.uint16), ('h', np.int16),
                                              ('i', np.int32), ('I', np.uint32), ('f', np.float32), ('d', np.float64)])
def test_reads_return_native_dtype(write_mifile, px_format, dtype):
    data = np.arange(2 * 4 * 6).reshape(2, 4, 6).astype(dtype)
    mi = write_mifile(data, px_format=px_format)
    mi.OpenForReading()
    for arr in [mi.Read(), mi.GetImage(1), mi.GetImage(0, cropROI=[1, 1, 3, 2]), mi.GetStack(0, 2),
                mi.Read(zRange=[0, 2, 2])]:
        assert arr.dtype == dtype
    np.testing.assert_array_equal(mi.GetImage(1, cropROI=[1, 1, 3, 2]), data[1, 1:3, 1:4])
    # arrays are writable (not views on a read-only buffer)
    img = mi.GetImage(0)
    img[0, 0] = 1
    mi.Close()


def test_read_big_endian(tmp_path):
    data = (np.arange(12).reshape(1, 3, 4) * 300).astype('>u2')
    assert data.tobytes()[:4] == b'\x00\x00\x01\x2c'    # really big-endian on disk
    fname = tmp_path / 'be.dat'
    fname.write_bytes(data.tobytes())
    mi = MI.MIfile(str(fname), {'hdr_len': 0, 'shape': [1, 3, 4], 'px_format': 'H', 'endian': '>'})
    mi.OpenForReading()
    np.testing.assert_array_equal(mi.GetImage(0), data[0])
    mi.Close()


def test_read_binary_native_dtype(tmp_path):
    mask = np.array([[0, 1, 255], [3, 4, 5]], dtype=np.uint8)
    fname = str(tmp_path / 'mask.raw')
    MI.WriteBinary(fname, mask, 'B')
    res = MI.ReadBinary(fname, (2, 3), 'B')
    assert res.dtype == np.uint8
    np.testing.assert_array_equal(res, mask)
    res[0, 0] = 7   # writable


def test_eof_raises(tmp_path):
    fname = tmp_path / 'short.dat'
    fname.write_bytes(b'\x00' * 10)
    mi = MI.MIfile(str(fname), {'hdr_len': 0, 'shape': [1, 4, 4], 'px_format': 'B'})
    mi.debugMode = False
    mi.OpenForReading()
    with pytest.raises(IOError):
        mi.GetImage(0)
    mi.Close()


# ---------------------------------------------------------------- overflow warnings

def test_warning_on_opening_integer_mifile(write_mifile, tmp_path):
    data = np.zeros((1, 2, 2), dtype=np.uint8)
    write_mifile(data, px_format='B', name='w')
    with pytest.warns(sf.IntegerOverflowWarning, match='native type'):
        MI.MIfile(str(tmp_path / 'w.dat'), {'shape': [1, 2, 2], 'px_format': 'B'})


def test_no_warning_on_opening_float_mifile(write_mifile, tmp_path, recwarn):
    write_mifile(np.zeros((1, 2, 2), dtype=np.float32), px_format='f', name='w')
    MI.MIfile(str(tmp_path / 'w.dat'), {'shape': [1, 2, 2], 'px_format': 'f'})
    assert not [w for w in recwarn if issubclass(w.category, sf.IntegerOverflowWarning)]


@pytest.mark.parametrize('data, px_format', [
    (np.array([[[0., 300.]]]), 'B'),         # too large for uint8
    (np.array([[[-1, 2]]]), 'B'),            # negative into unsigned
    (np.array([[[70000, 2]]]), 'H'),         # too large for uint16
    (np.array([[[np.nan, 2.]]]), 'B'),       # NaN has no integer representation
    (np.array([[[1e300, 2.]]]), 'f'),        # exceeds float32 max
])
def test_write_warns_on_overflow(tmp_path, data, px_format):
    mi = MI.MIfile(str(tmp_path / 'o.dat'), {'shape': list(data.shape), 'px_format': px_format})
    with pytest.warns(sf.IntegerOverflowWarning):
        mi.WriteData(data)


@pytest.mark.parametrize('data, px_format', [
    (np.array([[[0., 255.]]]), 'B'),
    (np.array([[[0, 65535]]], dtype=np.int64), 'H'),
    (np.array([[[1.5, np.nan]]]), 'f'),
    (np.array([[[3, 4]]], dtype=np.uint8), 'f'),
])
def test_write_no_warning_when_safe(tmp_path, recwarn, data, px_format):
    MI.MIfile(str(tmp_path / 'o.dat'), {'shape': list(data.shape), 'px_format': px_format}).WriteData(data)
    assert not [w for w in recwarn if issubclass(w.category, sf.IntegerOverflowWarning)]


def test_write_binary_warns_on_overflow(tmp_path):
    with pytest.warns(sf.IntegerOverflowWarning):
        MI.WriteBinary(str(tmp_path / 'm.raw'), np.array([0, 256]), 'B')


def test_as_float_if_integer():
    a = np.array([200, 200], dtype=np.uint8)
    assert np.all(a * a == 64)                    # the silent wrap-around this guards against
    f = sf.AsFloatIfInteger(a)
    assert f.dtype == np.float64 and np.all(f * f == 40000)
    x = np.array([1.5], dtype=np.float32)
    assert sf.AsFloatIfInteger(x) is x


def test_export_chunk(write_mifile, tmp_path, rng):
    data = rng.random((6, 8, 9)).astype(np.float32)
    mi = write_mifile(data, fps=10.0)
    out_dat, out_ini = str(tmp_path / 'chunk.dat'), str(tmp_path / 'chunk.ini')
    mi.Export(out_dat, out_ini, zRange=[0, 6, 2], cropROI=[1, 2, 4, 3])
    exp = MI.MIfile(out_dat, out_ini)
    np.testing.assert_array_equal(exp.Read(), data[0:6:2, 2:5, 1:5])
    # Frame rate is rescaled by the z step
    assert exp.GetFPS() == pytest.approx(5.0)
    exp.Close()


# ---------------------------------------------------------------- coarse-graining

def test_coarse_grain_frame_average():
    frame = np.arange(4 * 6, dtype=float).reshape(4, 6)
    cg = MI.CoarseGrainFrame(frame, bin_x=3, bin_y=2)
    assert cg.shape == (2, 2)
    np.testing.assert_allclose(cg[0, 0], frame[:2, :3].mean())
    np.testing.assert_allclose(cg[1, 1], frame[2:, 3:].mean())


def test_coarse_grain_frame_ignores_nans_and_drops_edges():
    frame = np.ones((5, 5))
    frame[0, 0] = np.nan
    frame[1, 1] = 3.0
    cg = MI.CoarseGrainFrame(frame, bin_x=2)
    # incomplete last row/column discarded
    assert cg.shape == (2, 2)
    # top-left block: values 1, 1, 3 (NaN ignored)
    assert cg[0, 0] == pytest.approx(5.0 / 3)
    s, c = MI.CoarseGrainFrame(frame, bin_x=2, return_sum_count=True)
    assert c[0, 0] == 3 and c[1, 1] == 4


def test_coarse_grain_all_nan_block_is_nan():
    frame = np.full((2, 2), np.nan)
    assert np.isnan(MI.CoarseGrainFrame(frame, 2)[0, 0])


def test_mifile_coarse_grain_matches_numpy(write_mifile, tmp_path, rng):
    data = rng.random((6, 8, 10)).astype(np.float32)
    mi = write_mifile(data)
    out = str(tmp_path / 'cg.dat')
    mi.CoarseGrain(bin_x=2, bin_y=4, bin_t=3, out_path=out,
                   metadata_filename=str(tmp_path / 'cg.ini'))
    cg = MI.MIfile(out, str(tmp_path / 'cg.ini'))
    res = cg.Read()
    expected = data.reshape(2, 3, 2, 4, 5, 2).mean(axis=(1, 3, 5))
    assert res.shape == expected.shape
    np.testing.assert_allclose(res, expected, rtol=1e-5)
    cg.Close()


# ---------------------------------------------------------------- validators

def test_validate_roi_and_zrange():
    assert MI.ValidateROI(None, (10, 20), replaceNone=True) == [0, 0, 20, 10]
    assert list(MI.Validate_zRange(None, 7)) == [0, 7, 1]
    assert list(MI.Validate_zRange([2, -1], 7)) == [2, 7, 1]


def test_merge_mifiles(write_mifile, tmp_path, rng):
    a = rng.random((2, 4, 5)).astype(np.float32)
    b = rng.random((3, 4, 5)).astype(np.float32)
    mia, mib = write_mifile(a, name='a'), write_mifile(b, name='b')
    merged_fname = str(tmp_path / 'merged.dat')
    merged_meta = str(tmp_path / 'merged.ini')
    MI.MergeMIfiles(merged_fname, [mia, mib], MergedMetadataFile=merged_meta)
    merged = MI.MIfile(merged_fname, merged_meta)
    np.testing.assert_array_equal(merged.Read(), np.concatenate([a, b]))
    merged.Close()
