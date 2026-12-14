"""Tests for DSH.SharedFunctions and DSH.Config (string parsing, ranges, ini files)."""
import numpy as np
import pytest

from DSH import SharedFunctions as sf
from DSH import Config as cf


@pytest.mark.parametrize('s, cast, expected', [
    ('[1, 2, 3]', int, [1, 2, 3]),
    ('(11, 9)', int, (11, 9)),
    ('[2.5, 1.5]', float, [2.5, 1.5]),
    ('None', None, None),
    ('True', bool, True),
    ('False', bool, False),
    ('3', int, 3),
])
def test_str_parse(s, cast, expected):
    assert sf.StrParse(s, cast) == expected


def test_str_parse_dict():
    assert sf.StrParse("{'boundary': 'fill', 'fillvalue': 0}") == {'boundary': 'fill', 'fillvalue': 0}


def test_numbers_in_strings():
    assert sf.AllIntInStr('CorrMap_d0012_t3') == [12, 3]
    assert sf.FirstIntInStr('img_042.dat') == 42
    assert sf.LastFloatInStr('a1.5_b-2.25') == pytest.approx(-2.25)


@pytest.mark.parametrize('rng_in, expected', [
    (None, [0, 10, 1]),
    ([2, 5], [2, 5, 1]),
    ([2, -1, 3], [2, 10, 3]),
    ((2, 5), [2, 5, 1]),
    ([-3, 5], [0, 5, 1]),
])
def test_validate_range(rng_in, expected):
    """The range given is not modified (regression: it was completed and clipped in place, and tuples failed)"""
    given = None if rng_in is None else type(rng_in)(rng_in)
    assert list(sf.ValidateRange(rng_in, MaxVal=10, MinVal=0)) == expected
    assert rng_in == given


def test_bisect_sorted_ascending_and_descending():
    """Regression: hi=None was passed to bisect.bisect, which fails on Python < 3.10."""
    assert sf.BisectSorted([1, 2, 3, 4], 2.5) == 2
    assert sf.BisectSorted([4, 3, 2, 1], 2.5) == 2


def test_report_angle_wraps():
    assert sf.ReportAngle(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    assert sf.ReportAngle(-3 * np.pi / 2) == pytest.approx(np.pi / 2)


def test_check_iterable_variable():
    assert sf.CheckIterableVariable(3, 2) == [3, 3]
    assert list(sf.CheckIterableVariable([1, 2], 2)) == [1, 2]


def test_tolerance():
    assert sf.IsWithinTolerance(1.0, 1.005, 0.01, True)
    assert not sf.IsWithinTolerance(1.0, 1.1, 0.01, True)
    assert sf.IsWithinTolerance(1.0, 1.05, 0.1, False)


def test_find_file_names(tmp_path):
    for n in ['CorrMap_d0001.dat', 'CorrMap_d0002.dat', 'other.txt', 'CorrMap_d0.ini']:
        (tmp_path / n).write_text('x')
    found = sf.FindFileNames(str(tmp_path), Prefix='CorrMap_d', Ext='.dat', Sort='ASC')
    assert found == ['CorrMap_d0001.dat', 'CorrMap_d0002.dat']


# ---------------------------------------------------------------- Config

def test_config_import_export_roundtrip(tmp_path):
    conf = cf.Config()
    conf.Import({'shape': [2, 40, 92], 'fps': 10.0, 'name': 'abc'}, section_name='meta')
    fname = str(tmp_path / 'c.ini')
    conf.Export(fname)
    conf2 = cf.Config(fname)
    assert conf2.Get('meta', 'shape', None, int) == [2, 40, 92]
    assert conf2.Get('meta', 'fps', None, float) == 10.0
    assert conf2.Get('meta', 'name') == 'abc'
    assert conf2.Get('meta', 'missing', 'dflt') == 'dflt'


def test_config_numpy_values_roundtrip(tmp_path):
    """Regression: with NumPy >= 2, str() of a list of NumPy scalars gives '[np.int64(5), ...]',
    which could not be read back from the ini file (e.g. the shape written by MergeMIfiles)."""
    meta = {'shape': [np.int64(5), np.uint64(64), 80],
            'roi': (np.int32(1), 2, np.int16(3), 4),
            'pos': [np.float32(0.1), np.float64(2.5)],
            'rows': [np.arange(3), np.array([1.5, 2.5])],
            'opts': {'n': np.int64(1), 'flag': np.bool_(True)},
            'fps': np.float32(10.0)}
    fname = str(tmp_path / 'np.ini')
    cf.ExportDict(meta, fname, section_name='meta')
    conf = cf.Config(fname)
    assert conf.Get('meta', 'shape', None, int) == [5, 64, 80]
    assert conf.Get('meta', 'roi', None, int) == (1, 2, 3, 4)
    assert conf.Get('meta', 'pos', None, float) == [0.1, 2.5]
    assert conf.Get('meta', 'rows') == [[0, 1, 2], [1.5, 2.5]]
    assert conf.Get('meta', 'opts') == {'n': 1, 'flag': True}
    assert conf.Get('meta', 'fps', None, float) == 10.0
    conf.Set('meta', 'lags', [np.int64(1), np.int64(2)])
    assert conf.Get('meta', 'lags', None, int) == [1, 2]


def test_config_reads_repo_corrmap_config(repo_test_data):
    import os
    conf = cf.Config(os.path.join(repo_test_data, 'CorrMapsConfig.ini'))
    assert conf.HasSection('kernel')
    assert conf.Get('kernel', 'sigma', None, float) == [2.5, 1.5]
    assert conf.Get('corrmap_parameters', 'lags', None, int) == [1]


# ---------------------------------------------------------------- analysis log
def test_analysis_log(tmp_path):
    """LogAnalysisStep appends started/note/completed lines with the run time, and failed lines with the error"""
    folder = str(tmp_path / 'out')
    with sf.LogAnalysisStep(folder, 'Test.Step', {'lags': list(range(40)), 'q': 1.5}) as log_step:
        log_step.Note('half way')
    with pytest.raises(ValueError):
        with sf.LogAnalysisStep(folder, 'Test.Fail'):
            raise ValueError('bad value')
    lines = (tmp_path / 'out' / sf.ANALYSIS_LOG_FNAME).read_text(encoding='utf-8').splitlines()
    assert len(lines) == 5
    assert 'Test.Step' in lines[0] and 'started' in lines[0] and '(40 values)' in lines[0] and 'q=1.5' in lines[0]
    assert 'note' in lines[1] and 'half way' in lines[1]
    assert 'completed' in lines[2] and lines[2].endswith(' s')
    assert 'failed' in lines[4] and 'ValueError: bad value' in lines[4]


def test_analysis_log_is_best_effort(tmp_path, caplog):
    """Regression: an error writing the analysis log made a successful step fail, or replaced the error of a failed step"""
    folder = tmp_path / 'out'
    # the log cannot be written: its name is taken by a folder
    (folder / sf.ANALYSIS_LOG_FNAME).mkdir(parents=True)
    with caplog.at_level('WARNING', logger='DSH.SharedFunctions'):
        with sf.LogAnalysisStep(str(folder), 'Test.Step') as log_step:
            log_step.Note('half way')
            result = 42
        with pytest.raises(ValueError, match='bad value'):
            with sf.LogAnalysisStep(str(folder), 'Test.Fail'):
                raise ValueError('bad value')
    assert result == 42
    # started, note, completed, started, failed
    assert caplog.text.count('could not be written') == 5


def test_analysis_log_current_folder_and_one_line_entries(tmp_path, monkeypatch):
    """Regression: folder '' (the current folder) raised FileNotFoundError, and line breaks in the messages
    broke the format of the log (one line per entry)"""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError):
        with sf.LogAnalysisStep('', 'Test.Lines', {'a': 'x\ny'}) as log_step:
            log_step.Note('first\nsecond\r\nthird')
            raise RuntimeError('line 1\nline 2')
    lines = (tmp_path / sf.ANALYSIS_LOG_FNAME).read_text(encoding='utf-8').splitlines()
    assert len(lines) == 3
    assert 'started' in lines[0] and lines[0].endswith('a=x y')
    assert 'note' in lines[1] and lines[1].endswith('first second third')
    assert 'failed' in lines[2] and lines[2].endswith('RuntimeError: line 1 line 2')
