"""Tests for DSH.MIstack: stacks of MIfiles (one per lagtime) and their coarse-graining."""
import os
import time

import numpy as np
import pytest

from DSH import Config as cf
from DSH import MIfile as MI
from DSH import MIstack as MIs

# Their string sort (1, 10, 2, 20, 37, 5) is not their numeric sort
LAGS = (1, 2, 5, 10, 20, 37)
N_IMG, NY, NX = 41, 4, 6


@pytest.fixture
def labeled_stack(tmp_path):
    """Folder of 'tau' MIfiles cI_d<lag>.dat in which every pixel of image t of lag L is L*1000 + t.

    Returns a factory: load_stack(mi_sort) -> MIstack loaded from the folder.
    """
    src = tmp_path / 'src'
    src.mkdir()
    meta = {'hdr_len': 0, 'shape': [N_IMG, NY, NX], 'px_format': 'f', 'fps': 10.0, 'px_size': 1.0}
    meta_fname = str(src / 'meta.ini')
    conf = cf.Config()
    conf.Import(meta, section_name='MIfile')
    conf.Export(meta_fname)
    for lag in LAGS:
        data = (lag * 1000.0 + np.arange(N_IMG))[:, None, None] * np.ones((1, NY, NX))
        MI.MIfile(str(src / 'cI_d{0}.dat'.format(lag)), meta).WriteData(data.astype(np.float32))
    stacks = []

    def _load(mi_sort='ASC'):
        stacks.append(MIs.LoadFolder(str(src), meta_fname, mi_prefix='cI_', mi_ext='.dat', mi_sort=mi_sort))
        return stacks[-1]

    yield _load
    for st in stacks:
        st.CloseAll()


def _expected_cg(lags, bin_tau, z_list, bin_t):
    """Expected value of each [lag group, time bin] of the coarse-grained labeled stack"""
    n_lag, n_T = len(lags) // bin_tau, len(z_list) // bin_t
    return np.array([[np.mean(lags[g * bin_tau:(g + 1) * bin_tau]) * 1000.0
                      + np.mean(z_list[j * bin_t:(j + 1) * bin_t]) for j in range(n_T)]
                     for g in range(n_lag)])


@pytest.mark.parametrize('mi_sort', ['ASC', 'DESC'])
@pytest.mark.parametrize('n_threads', [1, 4])
@pytest.mark.parametrize('merge', [False, True])
@pytest.mark.parametrize('bin_t, bin_tau, zRange', [(1, 1, None), (3, 2, [5, 38, 2])])
def test_coarse_grain_keeps_order(labeled_stack, tmp_path, monkeypatch, mi_sort, n_threads, merge,
                                  bin_t, bin_tau, zRange):
    """MIstack.CoarseGrain keeps lags in numeric order and time bins in time order: with several
    threads (here, the first chunk of time bins of each lag finishes after the others), with
    merge=True (all lags in one file) and whatever the order in which the MIfiles were loaded."""
    z_list = list(range(*MI.Validate_zRange(zRange, N_IMG)))
    orig_cgf = MI.CoarseGrainFrame

    def _slow_first_frame(frame, *args, **kwargs):
        # each frame is constant, and its value mod 1000 is its image index: the first
        # image is slow, so that the other threads process the next chunks in the meantime
        if np.nanmean(frame) % 1000 == z_list[0]:
            time.sleep(0.02)
        return orig_cgf(frame, *args, **kwargs)

    monkeypatch.setattr(MI, 'CoarseGrainFrame', _slow_first_frame)

    stack = labeled_stack(mi_sort)
    out_dir = str(tmp_path / 'out')
    out_path = os.path.join(out_dir, 'merged.dat') if merge else out_dir
    res = stack.CoarseGrain(bin_x=2, bin_t=bin_t, bin_tau=bin_tau, out_path=out_path, merge=merge,
                            zRange=zRange, n_threads=n_threads)

    lags_used = sorted(LAGS)[:len(LAGS) // bin_tau * bin_tau]
    expected = _expected_cg(lags_used, bin_tau, z_list, bin_t)
    idx_out = [int(round(np.mean(lags_used[g * bin_tau:(g + 1) * bin_tau]))) for g in range(len(expected))]
    if merge:
        assert res.MetaData.Get('MIfile', 'stack_shape', None, int) == [len(expected), expected.shape[1], NY // 2, NX // 2]
        assert res.MetaData.Get('MIfile', 'idx_list', None, int) == idx_out
        # merged file: C-ordered [n_lags, n_T, ny, nx]
        arr = res.Read(closeAfter=True).reshape(len(expected), expected.shape[1], NY // 2, NX // 2)
    else:
        assert res.IdxList == idx_out
        arr = np.stack([m.Read(closeAfter=True) for m in res.MIfiles])
        res.CloseAll()
    # every metapixel of an image has the same value
    np.testing.assert_array_equal(arr, np.broadcast_to(arr[:, :, :1, :1], arr.shape))
    np.testing.assert_allclose(arr[:, :, 0, 0], expected, rtol=0, atol=1e-3)


# ---------------------------------------------------------------- stacks in one merged MIfile

def _assert_stack_data(stack, data, idx_list):
    """stack has one MIfile per element of data along axis 0, with lag indexes idx_list"""
    n_mi, n_img, height, width = data.shape
    assert stack.Count() == n_mi
    assert stack.IdxList == list(idx_list)
    assert stack.ImgsPerMIfile == n_img
    assert tuple(stack.ImageShape()) == (height, width)
    assert stack.ImageNumber() == n_mi * n_img
    for i in range(n_mi):
        np.testing.assert_array_equal(stack.MIfiles[i].Read(), data[i])


def test_load_merged_file_from_export(tmp_path, rng):
    data = rng.random((3, 5, 4, 6)).astype(np.float32)
    idx_list = [2, 4, 8]
    merged, meta = str(tmp_path / 'merged.dat'), str(tmp_path / 'merged_meta.ini')
    MIs.Export(merged, meta, data=data, idx_list=idx_list, merge=True)

    stack = MIs.MIstack(merged, meta, Load=True)
    _assert_stack_data(stack, data, idx_list)
    # stack metadata: those of one MIfile
    assert stack.MetaData.Get('MIfile', 'shape', None, int) == [5, 4, 6]
    assert not stack.MetaData.HasOption('MIfile', 'stack_shape')
    assert not stack.MetaData.HasOption('MIfile', 'idx_list')
    assert stack.GetFilename() == [merged] * 3
    # images by MIfile, or counted from the beginning of the stack
    np.testing.assert_array_equal(stack.GetImage(3, MI_idx=2), data[2, 3])
    np.testing.assert_array_equal(stack.GetImage(7), data.reshape(15, 4, 6)[7])
    np.testing.assert_array_equal(stack.GetImage(1, MI_idx=1, cropROI=[2, 1, 3, 2]), data[1, 1, 1:3, 2:5])
    # values of one pixel, selected by lag index
    np.testing.assert_array_equal(stack.GetValues([1, 2], [0, 3], [4, 8]), data[1:, [0, 3], 1, 2])
    np.testing.assert_array_equal(stack.GetTimetrace([3, 5]), data[:, :, 3, 5])
    stack.CloseAll()


def test_load_merged_file_from_coarse_grain(labeled_stack, tmp_path):
    """The merged output of CoarseGrain loads as the stack written without merge, from the
    returned MIfile object, from its filename or from a pathlib.Path (default metadata filename)"""
    stack = labeled_stack()
    kwargs = dict(bin_x=2, bin_t=3, bin_tau=2, zRange=[5, 38, 2], n_threads=2)
    merged = tmp_path / 'cg' / 'merged.dat'
    cg_mi = stack.CoarseGrain(out_path=str(merged), merge=True, **kwargs)
    ref = stack.CoarseGrain(out_path=str(tmp_path / 'ref'), merge=False, **kwargs)
    ref_data = np.stack([m.Read() for m in ref.MIfiles])
    for src in [cg_mi, str(merged), merged]:
        cg_stack = MIs.MIstack(src, Load=True)
        _assert_stack_data(cg_stack, ref_data, ref.IdxList)
        assert cg_stack.GetFPS() == pytest.approx(ref.GetFPS())
        cg_stack.CloseAll()
    # the metadata of the MIfile object are left as they were
    assert cg_mi.MetaData.Get('MIfile', 'stack_shape', None, int) == list(ref_data.shape)
    cg_mi.Close()
    ref.CloseAll()


def test_stack_from_merged_file_exports_as_a_folder_stack(tmp_path, rng):
    """Files exported from a stack loaded from a merged file have no 'stack_shape'
    (unless merged again), and a merged export gives the same file"""
    data = rng.random((2, 6, 4, 4)).astype(np.float32)
    merged, meta = str(tmp_path / 'merged.dat'), str(tmp_path / 'merged_metadata.ini')
    MIs.Export(merged, meta, data=data, idx_list=[1, 3], merge=True)
    stack = MIs.MIstack(merged, Load=True)

    out_meta = str(tmp_path / 'exp' / 'meta.ini')
    fnames = stack.Export(str(tmp_path / 'exp'), out_meta, mi_prefix='cI_')
    assert not cf.LoadMetadata(out_meta, 'MIfile').HasOption('MIfile', 'stack_shape')
    folder_stack = MIs.LoadFolder(str(tmp_path / 'exp'), out_meta, mi_prefix='cI_')
    _assert_stack_data(folder_stack, data, [1, 3])
    folder_stack.CloseAll()
    assert len(fnames) == 2

    cg = stack.CoarseGrain(bin_x=2, out_path=str(tmp_path / 'cg'))
    assert not cf.LoadMetadata(str(tmp_path / 'cg' / 'cg_metadata.ini'), 'MIfile').HasOption('MIfile', 'stack_shape')
    cg.CloseAll()

    merged2 = str(tmp_path / 'merged2.dat')
    stack.Export(merged2, str(tmp_path / 'merged2_metadata.ini'), merge=True)
    with open(merged, 'rb') as f1, open(merged2, 'rb') as f2:
        assert f1.read() == f2.read()
    stack.CloseAll()


def test_export_does_not_copy_source_filename(tmp_path, rng):
    """Metadata exported from a stack have no 'filename' of the source (up to version 1.1, they had it, and
    MIfile(None, metadata) read the source file), also when merged; metadata given explicitly are kept"""
    data = rng.random((2, 3, 4, 5)).astype(np.float32)
    src_meta = str(tmp_path / 'src_metadata.ini')
    fnames = MIs.Export(str(tmp_path / 'src'), src_meta, data=data, idx_list=[1, 2],
                        metadata={'filename': str(tmp_path / 'src' / 'any.dat')})
    stack = MIs.MIstack(fnames, src_meta, Load=True)
    assert stack.MetaData.HasOption('MIfile', 'filename')
    for merge, out in [(False, str(tmp_path / 'exp')), (True, str(tmp_path / 'exp.dat'))]:
        out_meta = str(tmp_path / 'exp_metadata_{0}.ini'.format(int(merge)))
        MIs.Export(out, out_meta, stack=stack, merge=merge)
        assert not cf.LoadMetadata(out_meta, 'MIfile').HasOption('MIfile', 'filename')
    out_meta = str(tmp_path / 'exp_metadata_given.ini')
    MIs.Export(str(tmp_path / 'exp2'), out_meta, stack=stack, metadata={'filename': 'given.dat'})
    assert cf.LoadMetadata(out_meta, 'MIfile').Get('MIfile', 'filename') == 'given.dat'
    stack.CloseAll()


def test_load_merged_file_with_header_and_gaps(tmp_path, rng, caplog):
    data = rng.random((2, 3, 4, 5)).astype(np.float32)
    hdr, gap = 16, 8
    fname = str(tmp_path / 'merged.dat')
    with open(fname, 'wb') as f:
        f.write(b'\x00' * hdr)
        for img in data.reshape(6, 4, 5):
            f.write(img.tobytes())
            f.write(b'\xff' * gap)
    meta = {'hdr_len': hdr, 'gap_bytes': gap, 'shape': [6, 4, 5], 'stack_shape': [2, 3, 4, 5], 'px_format': 'f'}
    with caplog.at_level('WARNING', logger='DSH.MIstack'):
        stack = MIs.MIstack(fname, meta, Load=True)
    # no idx_list: MIfiles numbered from 0, with a warning
    assert 'no idx_list' in caplog.text
    _assert_stack_data(stack, data, [0, 1])
    np.testing.assert_array_equal(stack.GetImage(2, MI_idx=1), data[1, 2])
    stack.CloseAll()


@pytest.mark.parametrize('bad_meta, message', [({'shape': [7, 4, 5]}, 'do not match'),
                                               ({'idx_list': [1, 2, 3]}, 'idx_list has 3 elements'),
                                               ({'stack_shape': [6, 4, 5]}, 'stack_shape must be')])
def test_load_merged_file_inconsistent_metadata(tmp_path, bad_meta, message):
    fname = str(tmp_path / 'merged.dat')
    MI.MIfile(fname, {'shape': [6, 4, 5], 'px_format': 'f'}).WriteData(np.zeros((6, 4, 5), dtype=np.float32))
    meta = {'shape': [6, 4, 5], 'stack_shape': [2, 3, 4, 5], 'idx_list': [1, 2], 'px_format': 'f'}
    meta.update(bad_meta)
    with pytest.raises(ValueError, match=message):
        MIs.MIstack(fname, meta, Load=True)


def test_single_file_without_stack_shape(write_mifile, rng):
    """One MIfile whose metadata have no stack_shape: a stack of one MIfile,
    with the lag index read from the filename (as for a list of filenames)"""
    data = rng.random((4, 3, 5)).astype(np.float32)
    mi = write_mifile(data, name='cI_d7')
    for src in [mi, mi.FileName]:
        stack = MIs.MIstack(src, mi.GetMetadata() if isinstance(src, str) else None, Load=True)
        _assert_stack_data(stack, data[None], [7])
        stack.CloseAll()


def test_single_file_not_loaded():
    """Load=False: nothing is read, the file is the only element of MIfiles"""
    stack = MIs.MIstack('merged.dat', {'shape': [6, 4, 5], 'stack_shape': [2, 3, 4, 5]})
    assert stack.MIfiles == ['merged.dat']
    assert not stack._loaded


# ---------------------------------------------------------------- access to MIfiles and timetraces

def test_get_mifile_first_and_out_of_range(tmp_path, rng):
    """Regression: GetMIfile(0) returned None instead of the first MIfile"""
    data = rng.random((3, 2, 4, 4)).astype(np.float32)
    merged = str(tmp_path / 'merged.dat')
    MIs.Export(merged, str(tmp_path / 'merged_metadata.ini'), data=data, idx_list=[1, 2, 3], merge=True)
    stack = MIs.MIstack(merged, Load=True)
    for i in range(3):
        assert stack.GetMIfile(i) is stack.MIfiles[i]
    assert stack.GetMIfile(3) is None
    assert stack.GetMIfile(-1) is None
    stack.CloseAll()


def _get_values_reference(data, pxLocs, tList, lag_pos, lags, readConsecutive, lagFlip):
    """GetValues() as it used to be computed: contiguous pixels of the file from each location, [pixel, lag, time]"""
    n_mi, n_img, height, width = data.shape
    flat = data.reshape(n_mi, n_img, height * width)
    res = np.full((len(pxLocs), len(lag_pos), len(tList), readConsecutive), np.nan)
    for li, (pos, lag) in enumerate(zip(lag_pos, lags)):
        for ti, t in enumerate(tList):
            img = t - lag if lagFlip else t
            if img < 0:
                continue
            for pi, (r, c) in enumerate(pxLocs):
                res[pi, li, ti] = flat[pos, img, r * width + c:r * width + c + readConsecutive]
    return np.moveaxis(res, -1, 1).reshape(len(pxLocs) * readConsecutive, len(lag_pos), len(tList))


@pytest.mark.parametrize('px_format, dtype, out_dtype', [('f', np.float32, np.float32), ('d', np.float64, np.float64),
                                                         ('H', np.uint16, np.float32), ('i', np.int32, np.float64)])
@pytest.mark.parametrize('merged', [False, True])
@pytest.mark.filterwarnings('ignore::DSH.SharedFunctions.IntegerOverflowWarning')
def test_get_values_layout_and_dtype(tmp_path, rng, px_format, dtype, out_dtype, merged):
    """GetValues() returns [pixel (x readConsecutive), lag, time] read from memory-mapped files, allocated once with
    dtype float32 when pixels are exactly represented in float32, float64 otherwise; NaN for missing (flipped) values;
    consecutive pixels continue on the next row (as stored in the file)"""
    data = (rng.random((3, 6, 4, 5)) * 1000).astype(dtype)
    lags = [1, 2, 4]
    if merged:
        fname = str(tmp_path / 'merged.dat')
        MIs.Export(fname, str(tmp_path / 'merged_metadata.ini'), data=data, idx_list=lags, merge=True,
                   metadata={'px_format': px_format})
        stack = MIs.MIstack(fname, Load=True)
    else:
        meta = {'hdr_len': 0, 'shape': [6, 4, 5], 'px_format': px_format}
        fnames = []
        for pos, lag in enumerate(lags):
            fnames.append(str(tmp_path / 'cI_d{0}.dat'.format(lag)))
            MI.MIfile(fnames[-1], meta).WriteData(data[pos])
        stack = MIs.MIstack(fnames, meta, Load=True)
    pxLocs = [[0, 0], [2, 3], [3, 4], [1, 3]]
    tList = [0, 2, 3, 5]
    for rc in [1, 3]:
        for flip in [False, True]:
            locs = pxLocs if rc == 1 else pxLocs[:2] + [[1, 3]]   # [1, 3] + 3 pixels: continues on row 2
            res = stack.GetValues(locs, tList, [4, 1], do_squeeze=False, readConsecutive=rc, lagFlip=flip)
            assert res.dtype == out_dtype and res.shape == (len(locs) * rc, 2, len(tList))
            exp = _get_values_reference(data.astype(np.float64), locs, tList, [2, 0], [4, 1], rc, flip)
            np.testing.assert_array_equal(res, exp)
    # one pixel, one lag: squeezed time trace; GetTimetrace in the layout used by RateMaps
    np.testing.assert_array_equal(stack.GetValues([2, 3], tList, 2), data[1, tList, 2, 3])
    block = stack.GetTimetrace([1, 1], readConsecutive=3, lagFlip=False, squeezeResult=False)
    assert block.shape == (3, 3, 6)
    np.testing.assert_array_equal(block, np.moveaxis(data[:, :, 1, 1:4], -1, 0))
    # pixels beyond the end of the image: read as stored in the file (next image, here of the same MIfile)
    res = stack.GetValues([[3, 3]], [1], [2], do_squeeze=False, readConsecutive=4)
    np.testing.assert_array_equal(res[:, 0, 0], np.concatenate([data[1, 1, 3, 3:], data[1, 2, 0, :2]]))
    with pytest.raises(IOError):
        stack.GetValues([1, 1], [6], [1])
    stack.CloseAll()


def test_get_values_masks_float64(tmp_path, rng):
    """Averages on masks (whole images read once per time and lag, for all masks) are float64"""
    data = rng.random((2, 3, 4, 5)).astype(np.float32)
    fname = str(tmp_path / 'merged.dat')
    MIs.Export(fname, str(tmp_path / 'merged_metadata.ini'), data=data, idx_list=[1, 2], merge=True)
    stack = MIs.MIstack(fname, Load=True)
    masks = np.zeros((2, 4, 5))
    masks[0, :2] = 1
    masks[1, 1:, 2:] = 1
    res = stack.GetValues(list(masks), [0, 2], [1, 2], do_squeeze=False)
    assert res.dtype == np.float64 and res.shape == (2, 2, 2)
    exp = [[[np.mean(data[l, t] * m) / np.mean(m) for t in [0, 2]] for l in range(2)] for m in masks]
    np.testing.assert_allclose(res, exp, rtol=1e-12)
    stack.CloseAll()


def test_get_timetrace_stack_of_one_mifile(tmp_path, rng):
    """Regression: GetTimetrace() raised IndexError on a stack of one MIfile
    (it read the number of images from the second MIfile)"""
    data = rng.random((1, 6, 4, 5)).astype(np.float32)
    merged = str(tmp_path / 'merged.dat')
    MIs.Export(merged, str(tmp_path / 'merged_metadata.ini'), data=data, idx_list=[4], merge=True)
    stack = MIs.MIstack(merged, Load=True)
    assert stack.Count() == 1
    np.testing.assert_array_equal(stack.GetTimetrace([2, 3]), data[0, :, 2, 3])
    res, tvalues, idx_list, _ = stack.GetTimetrace([2, 3], zRange=[1, 6, 2], returnCoords=True)
    assert tvalues == [1, 3, 5]
    assert idx_list == [4]
    np.testing.assert_array_equal(res, data[0, 1:6:2, 2, 3])
    stack.CloseAll()


# ---------------------------------------------------------------- regressions: image ranges, closed files, errors

def test_out_of_range_images_of_merged_stack_raise(tmp_path, rng):
    """Regression: the MIfiles of a stack saved in a merged file read the images of the next (or previous) MIfiles
    for image indexes out of their range: GetImage(), Read() and GetValues() with masks returned wrong data"""
    data = rng.random((3, 3, 4, 5)).astype(np.float32)
    merged = str(tmp_path / 'merged.dat')
    MIs.Export(merged, str(tmp_path / 'merged_metadata.ini'), data=data, idx_list=[1, 2, 3], merge=True)
    stack = MIs.MIstack(merged, Load=True)
    mask = np.ones((4, 5))
    for read in [lambda: stack.MIfiles[0].GetImage(3), lambda: stack.MIfiles[1].GetImage(-4),
                 lambda: stack.MIfiles[0].Read(zRange=[0, 5]), lambda: stack.GetImage(3, MI_idx=0),
                 lambda: stack.GetImage(3, MI_idx=0, cropROI=[1, 1, 2, 2]),
                 lambda: stack.GetValues([mask], [3], [1]), lambda: stack.GetValues([mask], [-1], [2]),
                 lambda: stack.GetValues([0, 0], [3], [1]), lambda: stack.GetTimetrace([0, 0], zRange=[0, 4])]:
        with pytest.raises(IOError, match='out of range'):
            read()
    np.testing.assert_array_equal(stack.GetImage(-1, MI_idx=1), data[1, -1])
    np.testing.assert_allclose(stack.GetValues([mask], [2], [3]), data[2, 2].mean(dtype=np.float64), rtol=1e-12)
    stack.CloseAll()


def test_get_values_with_files_not_open(tmp_path, rng):
    """Regression: with OpenFiles=False, GetValues() with masks, or with consecutive pixels beyond the end of an image,
    failed (AttributeError: 'NoneType' object has no attribute 'seek'). The files are closed again afterwards"""
    data = rng.random((2, 3, 4, 5)).astype(np.float32)
    merged = str(tmp_path / 'merged.dat')
    MIs.Export(merged, str(tmp_path / 'merged_metadata.ini'), data=data, idx_list=[1, 2], merge=True)
    stack = MIs.MIstack(merged, Load=True, OpenFiles=False)
    res = stack.GetValues([[3, 3]], [1], [2], do_squeeze=False, readConsecutive=4)
    np.testing.assert_array_equal(res[:, 0, 0], np.concatenate([data[1, 1, 3, 3:], data[1, 2, 0, :2]]))
    masks = np.zeros((2, 4, 5))
    masks[0, :2] = 1
    masks[1, 1:, 2:] = 1
    res = stack.GetValues(list(masks), [0, 2], [1, 2], do_squeeze=False)
    exp = [[[np.mean(data[l, t] * m) / np.mean(m) for t in [0, 2]] for l in range(2)] for m in masks]
    np.testing.assert_allclose(res, exp, rtol=1e-12)
    assert not [m for m in stack.MIfiles if m.IsOpenReading()]
    stack.CloseAll()


def test_get_values_error_releases_the_file(tmp_path, rng):
    """Regression (Windows): GetValues() on a file shorter than its metadata say raised IOError, but the traceback
    of the error kept the file mapped in memory: it could not be deleted or overwritten"""
    data = rng.random((2, 3, 4, 5)).astype(np.float32)
    merged = str(tmp_path / 'merged.dat')
    MIs.Export(merged, str(tmp_path / 'merged_metadata.ini'), data=data, idx_list=[1, 2], merge=True)
    stack = MIs.MIstack(merged, Load=True, OpenFiles=False)
    with open(merged, 'r+b') as f:
        f.truncate(os.path.getsize(merged) - 4)
    with pytest.raises(IOError, match='bytes') as err:
        stack.GetValues([0, 0], [0], [2])
    # the traceback of the error is alive: the file can be overwritten and deleted
    with open(merged, 'wb') as f:
        f.write(b'\x00')
    os.remove(merged)
    assert err.value is not None


def test_default_mifiles_list_not_shared(tmp_path, rng):
    """Regression: the default MIfiles=[] was one list shared by all stacks: the MIfiles loaded by LoadFiles()
    in a stack created without MIfiles appeared in every stack created later without MIfiles"""
    meta = {'shape': [2, 3, 4], 'px_format': 'f'}
    fname = str(tmp_path / 'cI_d1.dat')
    MI.MIfile(fname, meta).WriteData(rng.random((2, 3, 4)).astype(np.float32))
    first = MIs.MIstack(MetaData=meta)
    first.LoadMetadata(MetaDataSection='MIfile')
    first.LoadFiles([fname])
    assert first.Count() == 1
    later = MIs.MIstack()
    assert later.MIfiles == [] and later.MIfiles is not first.MIfiles
    first.CloseAll()


@pytest.mark.filterwarnings('ignore::DSH.SharedFunctions.IntegerOverflowWarning')
def test_coarse_grain_integer_format_rounds_lag_averages(tmp_path):
    """Regression: with an integer px_format, the averages on lagtimes (bin_tau > 1) were truncated"""
    data = np.stack([np.full((2, 3, 4), 1, dtype=np.uint8), np.full((2, 3, 4), 2, dtype=np.uint8)])
    merged = str(tmp_path / 'merged.dat')
    MIs.Export(merged, str(tmp_path / 'merged_metadata.ini'), data=data, idx_list=[1, 2], merge=True,
               metadata={'px_format': 'B'})
    stack = MIs.MIstack(merged, Load=True)
    cg = stack.CoarseGrain(bin_tau=2, out_path=str(tmp_path / 'cg'), px_format='B', n_threads=1)
    res = cg.MIfiles[0].Read()
    # average 1.5: rounded to 2 (it was truncated to 1)
    assert res.dtype == np.uint8 and np.all(res == 2)
    cg.CloseAll()
    stack.CloseAll()
