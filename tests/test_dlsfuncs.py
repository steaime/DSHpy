"""Tests for DLSfuncs: reading and averaging ALV correlator files."""
import logging

import numpy as np
import pytest

from DSH import DLSfuncs


def _write_alv(path, tau, corr0, corr1):
    """Writes a minimal ALV-like .ASC file, as parsed by DLSfuncs.read_file()."""
    lines = ['ALV-7004 header line {0}'.format(i) for i in range(15)]
    lines += ['Angle [°]       :  90.0', 'Wavelength [nm]  :  632.8', 'Refractive Index :  1.332']
    lines += ['"Correlation"']
    lines += ['{0:.6e}\t{1:.6e}\t{2:.6e}'.format(*row) for row in zip(tau, corr0, corr1)]
    lines += ['"Count Rate"']
    lines += ['{0:.3f}\t{1:.3f}\t{2:.3f}'.format(t, 100.0, 101.0) for t in range(5)]
    path.write_text('\n'.join(lines) + '\n', encoding='latin-1')


def test_read_file_rows(tmp_path):
    """Regression: read_file() appended the last row of the correlations again for every line without tabs (the blank
    line and the header of the count rates), and the last row of the count rates for every line until the next
    header, or up to max_count rows at the end of the file"""
    lines = ['ALV-7004 header line {0}'.format(i) for i in range(15)]
    lines += ['Angle [°]       :  90.0', 'Wavelength [nm]  :  632.8', 'Refractive Index :  1.332', '"Correlation"']
    lines += ['{0:.5e}\t{1:.5e}\t{2:.5e}'.format(t, 0.5, 0.4) for t in [1e-3, 2e-3, 4e-3]]
    lines += ['', '"Count Rate"']
    lines += ['{0:.3f}\t{1:.3f}\t{2:.3f}'.format(t, 100.0 + t, 101.0) for t in range(4)]
    lines += ['', 'Monitor Diode\t 700871.20']
    (tmp_path / 'real_layout.ASC').write_bytes(('\r\n'.join(lines) + '\r\n').encode('latin-1'))
    res = DLSfuncs.read_file(str(tmp_path / 'real_layout.ASC'))
    np.testing.assert_allclose(res['corr'][:, 0], [1e-3, 2e-3, 4e-3])
    np.testing.assert_allclose(res['count'][:, 1], [100.0, 101.0, 102.0, 103.0])
    # count rates up to the end of the file
    (tmp_path / 'end_of_file.ASC').write_bytes(('\n'.join(lines[:-2]) + '\n').encode('latin-1'))
    assert DLSfuncs.read_file(str(tmp_path / 'end_of_file.ASC'))['count'].shape == (4, 3)


def test_merge_results_skips_file_with_wrong_length(tmp_path, caplog):
    """Regression: the warning for a corrupted file called get_fpath() without the folder,
    so merge_results() crashed with TypeError instead of skipping the file."""
    tau = np.logspace(-3, 2, 40)  # ms
    g = 0.8 * np.exp(-tau / 1.0)
    _write_alv(tmp_path / '0001_0001.ASC', tau, g, 1.02 * g)
    _write_alv(tmp_path / '0001_0002.ASC', tau[:30], g[:30], g[:30])  # truncated
    with caplog.at_level(logging.WARNING, logger='DSH'):
        res = DLSfuncs.merge_results(str(tmp_path))
    assert 'corrupted' in caplog.text and '0001_0002.ASC' in caplog.text
    # only the first file is averaged (both channels)
    np.testing.assert_allclose(res['avg_corr'][0][:len(tau)], 1.01 * g, rtol=1e-5)
    # g2-1 ~ exp(-2*tau/exptau) at short times: exptau = 2 ms
    assert res['exptau'][0] == pytest.approx(2.0, rel=1e-3)
    assert res['q'][0] == pytest.approx(4 * np.pi * 1.332 / 0.6328 * np.sin(np.pi / 4))  # 1/um


def test_dlsfuncs_do_not_plot(tmp_path):
    """Plotting moved to Plotter (DLSRawData, DLSCorrelations, DLSDistribution): DLSfuncs only computes"""
    import inspect
    assert 'plot' not in inspect.signature(DLSfuncs.read_file).parameters
    assert 'plot' not in inspect.signature(DLSfuncs.pseudo_contin).parameters
    assert not {'plot', 'out_folder'} & set(inspect.signature(DLSfuncs.merge_results).parameters)
    tau = np.logspace(-3, 2, 40)  # ms
    g = 0.8 * np.exp(-tau / 1.0)
    _write_alv(tmp_path / '0001_0001.ASC', tau, g, g)
    res = DLSfuncs.read_file(str(tmp_path / '0001_0001.ASC'))
    assert 'plot' not in res
    np.testing.assert_allclose(res['corr'][:len(tau), 1], g, rtol=1e-5)
    DLSfuncs.merge_results(str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ['0001_0001.ASC']  # no figure saved
