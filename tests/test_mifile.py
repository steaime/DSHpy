"""Tests for DSH.MIfile: binary multi-image file I/O and coarse-graining."""
import os
import struct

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
    # regression: with NumPy 2, float32 extrema were compared with the limits of the integer type
    # converted to float32 (2**31 - 1 -> 2**31): these values were stored as -2**31 and 0 without warning
    (np.array([[[2.**31, 2.]]], dtype=np.float32), 'i'),
    (np.array([[[2.**32, 2.]]], dtype=np.float32), 'I'),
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
    """The ROI and the range given are not modified (regression: sizes -1 and missing steps were replaced in place)"""
    assert MI.ValidateROI(None, (10, 20), replaceNone=True) == [0, 0, 20, 10]
    roi = [2, 3, -1, -1]
    assert MI.ValidateROI(roi, (10, 20)) == [2, 3, 18, 7] and roi == [2, 3, -1, -1]
    assert MI.ValidateROI((2, 3, 4, -1), (10, 20)) == [2, 3, 4, 7]
    assert list(MI.Validate_zRange(None, 7)) == [0, 7, 1]
    z_range = [2, -1]
    assert list(MI.Validate_zRange(z_range, 7)) == [2, 7, 1] and z_range == [2, -1]


# ---------------------------------------------------------------- reads: crops, steps, timetraces

def _write_raw(fname, data, hdr=0, gap=0):
    """Writes the images of data (already with the dtype/byte order to be stored) with a header and gaps"""
    with open(fname, 'wb') as f:
        f.write(b'\x07' * hdr)
        for img in data:
            f.write(img.tobytes())
            f.write(b'\xff' * gap)


@pytest.mark.filterwarnings('ignore::DSH.SharedFunctions.IntegerOverflowWarning')
@pytest.mark.parametrize('dtype, px_format, endian, hdr, gap', [('<f4', 'f', '', 16, 0), ('>u2', 'H', '>', 5, 6),
                                                                ('u1', 'B', '', 0, 3), ('<f8', 'd', '<', 3, 0)])
def test_reads_with_header_gaps_endianness(tmp_path, rng, dtype, px_format, endian, hdr, gap):
    """Read() with steps and crops (allocated once), GetImage() with crops in x (one read of the rows of the ROI)
    and GetTimetraces() (memory-mapped file) on files with header, gaps between images and any byte order"""
    data = (rng.random((7, 9, 11)) * 250).astype(dtype)
    fname = str(tmp_path / 'raw.dat')
    _write_raw(fname, data, hdr, gap)
    mi = MI.MIfile(fname, {'hdr_len': hdr, 'gap_bytes': gap, 'shape': list(data.shape), 'px_format': px_format, 'endian': endian})
    mi.OpenForReading()
    for roi in [None, [3, 2, 5, 4], [0, 1, 11, 3], [10, 0, 1, 9], [2, 3, -1, -1]]:
        y0, x0 = (0, 0) if roi is None else (roi[1], roi[0])
        sl = (slice(None), slice(None)) if roi is None else (slice(y0, None if roi[3] < 0 else y0 + roi[3]),
                                                             slice(x0, None if roi[2] < 0 else x0 + roi[2]))
        for zr in [None, [1, 7, 2], [6, 7, 1]]:
            res = mi.Read(zRange=zr, cropROI=None if roi is None else list(roi))
            exp = data[slice(*zr) if zr else slice(None)][(slice(None),) + sl]
            assert res.dtype == np.dtype(dtype) and res.flags.c_contiguous
            np.testing.assert_array_equal(res, exp)
        img = mi.GetImage(5, cropROI=None if roi is None else list(roi))
        np.testing.assert_array_equal(img, data[5][sl])
    px = [[0, 0], [8, 10], [4, 7], [4, 7], [2, 0]]
    np.testing.assert_array_equal(mi.GetTimetraces(px), data[:, [p[0] for p in px], [p[1] for p in px]].T.astype(float))
    np.testing.assert_array_equal(mi.GetTimetraces([8, 10], zRange=[1, 6, 2]), data[1:6:2, 8, 10].astype(float))
    assert mi.GetTimetraces([8, 10]).dtype == np.float64
    with pytest.raises(IndexError):
        mi.GetTimetraces([9, 0])
    mi.Close()


def test_offsets_are_python_ints_and_no_debug_checks(write_mifile, rng):
    """Offsets are exact Python ints (no float64 from np.uint64 * int), and the bounds check of every read
    (debugMode) is off by default"""
    mi = write_mifile(rng.random((3, 4, 5)).astype(np.float32))
    assert mi.debugMode is False
    offset = mi._get_offset(img_idx=np.uint64(2), row_idx=1, col_idx=np.int64(3))
    assert type(offset) is int and offset == (2 * 20 + 1 * 5 + 3) * 4
    big = MI.MIfile(None, {'shape': [10**6, 4096, 4096], 'px_format': 'd', 'hdr_len': 1, 'gap_bytes': 3})
    assert big._get_offset(img_idx=10**6 - 1, row_idx=4095, col_idx=4095) == 1 + (10**6 * 4096**2 - 1) * 8 + (10**6 - 1) * 3


@pytest.mark.filterwarnings('ignore::DSH.SharedFunctions.IntegerOverflowWarning')
def test_eof_raises_on_crops(tmp_path):
    fname = tmp_path / 'short.dat'
    fname.write_bytes(b'\x00' * 20)
    mi = MI.MIfile(str(fname), {'hdr_len': 0, 'shape': [2, 4, 4], 'px_format': 'B'})
    mi.OpenForReading()
    with pytest.raises(IOError):
        mi.GetImage(1, cropROI=[1, 1, 2, 2])
    with pytest.raises(IOError):
        mi.GetTimetraces([3, 3])
    mi.Close()


# ---------------------------------------------------------------- writes in chunks

@pytest.mark.parametrize('max_buffer', [None, 7])
def test_write_in_chunks_same_bytes(tmp_path, monkeypatch, max_buffer):
    """WriteData() and WriteBinary() convert and write arrays in chunks (here a few bytes): the file has the bytes
    of astype().tobytes() of the whole array, for C-contiguous and non-contiguous arrays (transposed, strided)"""
    monkeypatch.setattr(MI, 'WRITE_CHUNK_BYTES', 40)
    rng = np.random.default_rng(1)
    base = rng.random((6, 5, 7)) * 200
    arrays = [base, np.moveaxis(base, 0, -1), base[:, ::2, 1::3], base.astype(np.float32).transpose(1, 0, 2), base.astype(np.int64)]
    for k, arr in enumerate(arrays):
        for px_format in ['B', 'f', 'd', 'H']:
            fname = str(tmp_path / 'w{0}{1}.dat'.format(k, px_format))
            mi = MI.MIfile(fname, {'shape': list(arr.shape), 'px_format': px_format})
            if max_buffer is not None:
                mi.MaxBufferSize = max_buffer
            mi.WriteData(arr)
            with open(fname, 'rb') as f:
                assert f.read() == np.asarray(arr).ravel().astype(MI._data_types[px_format]).tobytes()
            MI.WriteBinary(fname, arr, px_format)
            with open(fname, 'rb') as f:
                assert f.read() == np.asarray(arr).ravel().astype(MI._data_types[px_format]).tobytes()
    # append mode, several writes
    fname = str(tmp_path / 'app.dat')
    mi = MI.MIfile(fname, {'shape': [12, 5, 7], 'px_format': 'f'})
    mi.WriteData(base, closeAfter=False)
    mi.WriteData(base[::-1], closeAfter=True)
    np.testing.assert_array_equal(MI.MIfile(fname, {'shape': [12, 5, 7], 'px_format': 'f'}).Read(closeAfter=True),
                                  np.concatenate([base, base[::-1]]).astype(np.float32))


def test_check_cast_overflow_in_chunks(monkeypatch, recwarn):
    """CheckCastOverflow() computes extrema in chunks, on finite values only: same warnings as on the whole array"""
    monkeypatch.setattr(sf, 'CHECK_CHUNK_ELEMS', 5)
    a = np.linspace(-3, 3, 60).reshape(3, 4, 5)
    a[1, 2, 3] = np.nan
    a[2, 0, 0] = np.inf
    with pytest.warns(sf.IntegerOverflowWarning, match='2 NaN/inf values'):
        assert sf.CheckCastOverflow(a, np.uint8)
    with pytest.warns(sf.IntegerOverflowWarning, match='2 NaN/inf values'):
        assert sf.CheckCastOverflow(a[:, ::2, :], np.int16)   # non-contiguous
    big = a.copy()
    big[0, 1, 1] = -1e300
    with pytest.warns(sf.IntegerOverflowWarning, match='values up to 1e[+]300'):
        assert sf.CheckCastOverflow(big, np.float32)
    with pytest.warns(sf.IntegerOverflowWarning, match='values up to 1e[+]300'):
        assert sf.CheckCastOverflow(np.asfortranarray(big), np.float32)
    recwarn.clear()
    assert not sf.CheckCastOverflow(a, np.float32)                      # NaN/inf are not overflows of floats
    assert not sf.CheckCastOverflow(np.full((4, 3), np.nan), np.float32)
    assert not sf.CheckCastOverflow(np.array([2**63 - 1, 5], dtype=np.uint64), np.float32)
    assert not sf.CheckCastOverflow(np.arange(12.).reshape(3, 4)[:, ::2], np.uint8)
    assert not [w for w in recwarn if issubclass(w.category, sf.IntegerOverflowWarning)]
    with pytest.warns(sf.IntegerOverflowWarning, match=r'range \[-3.0, 300.0\]'):
        assert sf.CheckCastOverflow(np.array([-3., 300.]), np.uint8)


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


# ---------------------------------------------------------------- regressions: export, image ranges, errors

@pytest.mark.filterwarnings('ignore::DSH.SharedFunctions.IntegerOverflowWarning')
def test_export_non_native_byte_order(tmp_path):
    """Regression: Export() kept the endianness of the source in the exported metadata, but wrote the data with the
    byte order of this computer (big-endian files were exported byte-swapped), and exported the keys that only
    describe the source file (filename, stack_shape and idx_list of a merged file)"""
    data = (np.arange(2 * 3 * 4).reshape(2, 3, 4) * 300).astype('>u2')
    fname = str(tmp_path / 'be.dat')
    _write_raw(fname, data)
    mi = MI.MIfile(fname, {'shape': [2, 3, 4], 'px_format': 'H', 'endian': '>', 'filename': fname,
                           'stack_shape': [1, 2, 3, 4], 'idx_list': [5]})
    out_dat, out_ini = str(tmp_path / 'exp.dat'), str(tmp_path / 'exp.ini')
    for zr, roi, expected in [(None, None, data), ([1, 2], [1, 1, 2, 2], data[1:2, 1:3, 1:3])]:
        mi.Export(out_dat, out_ini, zRange=zr, cropROI=roi)
        exp = MI.MIfile(out_dat, out_ini)
        np.testing.assert_array_equal(exp.Read(closeAfter=True), expected)
        assert exp.Endianness == ''
        assert not [k for k in ['filename', 'stack_shape', 'idx_list'] if k in exp.GetMetadata()]
    MI.MIcopy(fname, mi.GetMetadata(), out_dat, out_ini, crop_zRange=[1, 2])
    np.testing.assert_array_equal(MI.MIfile(out_dat, out_ini).Read(closeAfter=True), data[1:2])
    mi.Close()


def test_export_validates_before_writing_and_logs_written_file(write_mifile, tmp_path, caplog):
    """Regression: Export() opened (and emptied) the output file before reading the source, so that an invalid zRange
    or cropROI left an empty file and an open file handle; Export() and WriteData() logged the name of the source
    file ('MIfile <source> was already open', 'written to MIfile <source>') while writing another file"""
    data = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    mi = write_mifile(data, name='src')
    out_dat, out_ini = tmp_path / 'out.dat', tmp_path / 'out.ini'
    out_dat.write_bytes(b'previous content')
    with pytest.raises(IOError):
        mi.Export(str(out_dat), str(out_ini), zRange=[0, 4])
    with pytest.raises(AssertionError):
        mi.Export(str(out_dat), str(out_ini), cropROI=[0, 0, 6, 2])
    assert out_dat.read_bytes() == b'previous content' and not out_ini.exists()
    assert mi.WriteFileHandle is None
    with caplog.at_level('DEBUG', logger='DSH.MIfile'):
        mi.Export(str(out_dat), str(out_ini), zRange=[1, 3])
        assert 'written to MIfile ' + str(out_dat) in caplog.text and 'was already open' not in caplog.text
        np.testing.assert_array_equal(MI.MIfile(str(out_dat), str(out_ini)).Read(closeAfter=True), data[1:3])
        other = MI.MIfile(str(tmp_path / 'named.dat'), {'shape': [1, 4, 5], 'px_format': 'f'})
        other.OpenForWriting(str(tmp_path / 'written.dat'))
        caplog.clear()
        other.WriteData(data[:1])
        assert 'written to MIfile ' + str(tmp_path / 'written.dat') in caplog.text and 'named.dat' not in caplog.text
    mi.Close()


def test_image_indexes_out_of_range_raise(tmp_path):
    """Regression: image indexes out of the file were not checked. With more data in the file than its metadata
    say (e.g. one MIfile of a stack saved in a merged file), reads silently returned the data that follow"""
    data = np.arange(6 * 3 * 4, dtype=np.float32).reshape(6, 3, 4)
    fname = str(tmp_path / 'long.dat')
    _write_raw(fname, data)
    # the metadata only describe the first 4 images
    mi = MI.MIfile(fname, {'shape': [4, 3, 4], 'px_format': 'f'})
    mi.OpenForReading()
    for read in [lambda: mi.GetImage(4), lambda: mi.GetImage(-5), lambda: mi.GetImage(4, cropROI=[1, 1, 2, 2]),
                 lambda: mi.Read(zRange=[0, 5]), lambda: mi.Read(zRange=[2, 6, 2]), lambda: mi.Read(zRange=[3, 5], cropROI=[0, 0, 2, 2]),
                 lambda: mi.GetStack(3, 2), lambda: mi.GetStack(-1, 1), lambda: mi.GetTimetraces([1, 1], zRange=[0, 5]),
                 lambda: mi.zAverage(zRange=[0, 5], memSave=True),
                 lambda: mi.CoarseGrain(zRange=[0, 5], out_path=str(tmp_path / 'cg.dat'))]:
        with pytest.raises(IOError, match='out of range'):
            read()
    assert not os.path.exists(str(tmp_path / 'cg.dat'))
    np.testing.assert_array_equal(mi.GetImage(-4), data[0])
    np.testing.assert_array_equal(mi.GetStack(2), data[2:4])
    np.testing.assert_array_equal(mi.Read(zRange=[1, -1]), data[1:4])
    # empty ranges (as range(5, 3)): no image. Read(zRange=[5, 3]) used to read from image 5 to the end of the file
    for zr in [[5, 3], [3, 1, 1], [5, 3, 2]]:
        assert mi.Read(zRange=zr).shape == (0, 3, 4)
    assert mi.GetStack(5).shape == (0, 3, 4)
    assert mi.GetTimetraces([1, 1], zRange=[3, 1]).shape == (0,)
    with pytest.raises(ValueError, match='no image'):
        mi.CoarseGrain(zRange=[3, 1], out_path=str(tmp_path / 'cg.dat'))
    mi.Close()


def test_failed_reads_release_the_file(tmp_path):
    """Regression (Windows): GetTimetraces() with images out of range (IndexError) or on a file shorter than its
    metadata say (IOError) left the file mapped in memory as long as the traceback of the error was alive
    (e.g. in Jupyter): the file could not be deleted or overwritten"""
    data = np.arange(4 * 3 * 5, dtype=np.float32).reshape(4, 3, 5)
    fname = str(tmp_path / 'm.dat')
    MI.MIfile(fname, {'shape': [4, 3, 5], 'px_format': 'f'}).WriteData(data)
    with pytest.raises(IOError, match='out of range') as err_range:
        MI.MIfile(fname, {'shape': [4, 3, 5], 'px_format': 'f'}).GetTimetraces([1, 2], zRange=[0, 10])
    with pytest.raises(IOError, match='bytes') as err_short:
        MI.MIfile(fname, {'shape': [6, 3, 5], 'px_format': 'f'}).GetTimetraces([1, 2])
    # the tracebacks of the errors are alive: the file can be overwritten and deleted
    with open(fname, 'wb') as f:
        f.write(b'\x00')
    os.remove(fname)
    assert err_range.value is not None and err_short.value is not None


def test_sizes_are_python_ints(write_mifile, rng):
    """Sizes of MIfiles are Python ints. They were np.uint64: str(MIfile) showed 'np.uint64(2)' with NumPy 2,
    and np.uint64(3) - 20 wraps around"""
    mi = write_mifile(rng.random((2, 3, 4)).astype(np.float32))
    for val in [mi.ImgNumber, mi.ImgHeight, mi.ImgWidth, mi.PxPerImg, mi.hdrSize, mi.gapBytes, mi.MaxBufferSize,
                mi.ImageNumber(), mi.ImageHeight(), mi.ImageWidth(), mi.HeaderSize(), mi.CountBytes()] + mi.Shape + mi.ImageShape():
        assert type(val) is int
    assert '| Shape         : [2, 3, 4] px' in str(mi)
    assert mi.ImageHeight() - 20 == -17
    assert mi.CountBytes() == 2 * 3 * 4 * 4


def test_coarse_grain_integer_format_rounds(write_mifile, tmp_path, recwarn):
    """Regression: with an integer px_format, MIfile.CoarseGrain() truncated the averages, and NumPy warned
    (RuntimeWarning: invalid value encountered in cast) when the output array was filled with NaN"""
    data = np.array([[[1, 2, 3, 3], [2, 2, 4, 5]],
                     [[10, 10, 0, 0], [10, 11, 0, 1]]], dtype=np.uint8)
    mi = write_mifile(data, px_format='B')
    out = str(tmp_path / 'cg.dat')
    mi.CoarseGrain(bin_x=2, out_path=out, px_format='B', metadata_filename=str(tmp_path / 'cg.ini'))
    res = MI.MIfile(out, str(tmp_path / 'cg.ini')).Read(closeAfter=True)
    # averages 1.75, 3.75, 10.25, 0.25: rounded to 2, 4, 10, 0 (they were truncated to 1, 3, 10, 0)
    expected = np.rint(data.reshape(2, 1, 2, 2, 2).mean(axis=(2, 4)))
    assert res.dtype == np.uint8
    np.testing.assert_array_equal(res, expected)
    assert not [w for w in recwarn if w.category is RuntimeWarning]


def test_write_binary_with_header(tmp_path):
    """Regression: WriteBinary() with hdr_list called struct.pack() with the format only, and failed for any header"""
    data = np.arange(6, dtype=np.uint8).reshape(2, 3)
    fname = str(tmp_path / 'hdr.raw')
    MI.WriteBinary(fname, data, 'B', hdr_list=[{'format': 'i', 'value': 7}, ('2h', (1, -2)), '2x', b'AB'])
    hdr = struct.pack('i', 7) + struct.pack('2h', 1, -2) + b'\x00\x00' + b'AB'
    with open(fname, 'rb') as f:
        assert f.read() == hdr + data.tobytes()
    np.testing.assert_array_equal(MI.ReadBinary(fname, (2, 3), 'B', offset=len(hdr)), data)
