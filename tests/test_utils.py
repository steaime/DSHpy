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
])
def test_validate_range(rng_in, expected):
    assert list(sf.ValidateRange(rng_in, MaxVal=10, MinVal=0)) == expected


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


def test_config_reads_repo_corrmap_config(repo_test_data):
    import os
    conf = cf.Config(os.path.join(repo_test_data, 'CorrMapsConfig.ini'))
    assert conf.HasSection('kernel')
    assert conf.Get('kernel', 'sigma', None, float) == [2.5, 1.5]
    assert conf.Get('corrmap_parameters', 'lags', None, int) == [1]
