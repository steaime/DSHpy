"""Tests for the command-line entry points (dsh-corrmaps, dsh-sals)."""
import importlib
import logging
import os
import sys

import numpy as np
import pytest

from DSH import Config, CorrMaps, Kernel, MIfile, SALS
from DSH import serial_SALSanalysis, serial_corrmap_calc

# dsh-corrmaps flags that skip all the steps of the 'input_N' sections
SKIP_INPUT_STEPS = ['-skip_cmap', '-skip_vmap', '-skip_vmap_assemble', '-skip_displ', '-skip_grad']


def test_cli_modules_expose_main():
    assert callable(serial_corrmap_calc.main)
    assert callable(serial_SALSanalysis.main)


def test_sals_cli_import_has_no_side_effects(tmp_path, monkeypatch):
    """Regression: importing serial_SALSanalysis used to run the script, create a log
    file in the current folder and attach a handler to the root logger."""
    monkeypatch.chdir(tmp_path)
    n_handlers = len(logging.getLogger().handlers)
    importlib.reload(serial_SALSanalysis)
    assert list(tmp_path.iterdir()) == []
    assert len(logging.getLogger().handlers) == n_handlers


def test_sals_cli_without_config_returns_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['dsh-sals'])
    root = logging.getLogger()
    n_handlers, level = len(root.handlers), root.level
    assert serial_SALSanalysis.main() == 1
    assert (tmp_path / 'serial_SALS.log').is_file()
    assert len(root.handlers) == n_handlers
    assert root.level == level


@pytest.mark.parametrize('omitted', ['times', 'pixel_mask'])
def test_sals_cli_minimal_config(tmp_path, monkeypatch, write_mifile, rng, omitted):
    """Regression: dsh-sals (SALS.LoadFromConfig()) failed with TypeError (expected str, bytes or
    os.PathLike object, not NoneType) on configuration files without [ImgTimes] and [ExpTimes]
    (read by ROIproc.LoadFromConfig()), or without SALS.raw_mask, though they are optional:
    image times then come from the fps, the exposure time is 1, and all pixels are used.
    The SLS analysis gives the average intensity in each annulus."""
    n, fps, shape = 4, 2.0, (32, 40)
    data = rng.random((n,) + shape).astype(np.float32)
    mi = write_mifile(data, fps=fps, name='images')
    Config.ExportDict({'hdr_len': 0, 'shape': list(data.shape), 'px_format': 'f', 'fps': fps, 'px_size': 1.0},
                      str(tmp_path / 'images_metadata.ini'), section_name='MIfile')
    cfg = ('[General]\nfolder = ' + str(tmp_path) + '\n'
           '[MIfile]\nfilename = images.dat\nmetadata_file = images_metadata.ini\n'
           '[SALS]\nctrpos = [20, 16]\nrslices = [2, 7, 14]\naslices = [-3.15, 3.15]\n')
    if omitted == 'times':
        MIfile.WriteBinary(str(tmp_path / 'px_mask.raw'), np.ones(shape, dtype=np.uint8), 'B')
        cfg += 'raw_mask = px_mask.raw\n'
    else:
        np.savetxt(str(tmp_path / 'times.txt'), np.arange(n) / fps)
        cfg += '[ImgTimes]\nfile = times.txt\n[ExpTimes]\nvalues = [1]\n'
    (tmp_path / 'cfg.ini').write_text(cfg + '[Analysis]\ntype = SLS\nout_folder = out\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['dsh-sals', str(tmp_path / 'cfg.ini')])
    assert serial_SALSanalysis.main() == 0
    out = tmp_path / 'out'
    np.testing.assert_allclose(np.loadtxt(out / 'imgTimes.dat'), np.arange(n) / fps)
    assert Config.Config(str(out / 'SALSconfig.ini')).Get('ExpTimes', 'values', None, float) == [1]
    rois = SALS.SALS(mi, [20, 16], [[2, 7, 14], [-3.15, 3.15]]).ROIs  # 2 annuli
    iavg = np.loadtxt(out / 'Iavg.dat')  # one row per ROI: r, theta, I(t0), I(t1), ...
    np.testing.assert_allclose(iavg[:, 2:], [[data[t][rois == r].mean() for t in range(n)] for r in range(2)],
                               rtol=1e-6)


def test_corrmaps_cli_nonaff_only_logs_to_its_folder(tmp_path, monkeypatch):
    """Regression: the non-affine step wrote its log to `out_folder`, which is only set by the
    'input_N' sections: with those steps skipped, main() crashed with UnboundLocalError."""
    cfg = tmp_path / 'cfg.ini'
    cfg.write_text('[global]\nroot = ' + str(tmp_path) + '\n\n'
                   '[nonaff_0]\nout_folder = naff\ncmaps_fw_folder = fw\ncmaps_bk_folder = bk\n')
    monkeypatch.setattr(sys, 'argv', ['dsh-corrmaps', str(cfg), '-silent'] + SKIP_INPUT_STEPS)
    root = logging.getLogger()
    n_handlers, level = len(root.handlers), root.level
    with pytest.raises(OSError, match='not found'):  # there are no correlation maps to load
        serial_corrmap_calc.main()
    assert 'NonAffMaps' in (tmp_path / 'naff' / 'DSH.log').read_text()
    assert len(root.handlers) == n_handlers
    assert root.level == level


def test_corrmaps_cli_computes_correlation_maps(tmp_path, monkeypatch, write_mifile, speckle_stack):
    """Regression: dsh-corrmaps passed the kernel_specs of the configuration file (a dict) to
    CorrMaps, which needs a Kernel object (AttributeError: 'dict' object has no attribute 'Padding').
    kernel_specs as in the default configuration file: the kernel extends int(sigma*cutoff)
    pixels on each side of its center, here 2."""
    meta = {'hdr_len': 0, 'shape': [3, 24, 30], 'px_format': 'f', 'fps': 1.0, 'px_size': 1.0}
    mi = write_mifile(speckle_stack(n_img=3, shape=(24, 30)).astype(np.float32), name='images')
    Config.ExportDict(meta, str(tmp_path / 'images_metadata.ini'), section_name='MIfile')
    cfg = tmp_path / 'cfg.ini'
    cfg.write_text('[global]\nroot = ' + str(tmp_path) + '\n'
                   "kernel_specs = {'type':'Gauss','sigma':1.0,'cutoff':2,'padding':1}\n"
                   'lag_list = [1, 2]\n\n'
                   '[input_1]\nmi_file = images.dat\nmeta_file = images_metadata.ini\nout_folder = cli\n')
    monkeypatch.setattr(sys, 'argv', ['dsh-corrmaps', str(cfg), '-silent', '-skip_naff'] + SKIP_INPUT_STEPS[1:])
    serial_corrmap_calc.main()
    ker = Kernel.Kernel()
    ker.Initialize((5, 5), 'Gauss', {'sigma': 1.0}, padding=True)
    CorrMaps.CorrMaps(mi, str(tmp_path / 'direct'), [1, 2], ker).Compute()
    for fname in ['CorrMap_d0.dat', 'CorrMap_d0001.dat', 'CorrMap_d0002.dat']:
        assert (tmp_path / 'cli' / fname).read_bytes() == (tmp_path / 'direct' / fname).read_bytes()


def test_corrmaps_cli_one_log_per_folder(tmp_path):
    """Regression: logging.basicConfig() does nothing once the root logger has a handler,
    so the log of every analysis went to the first output folder."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        serial_corrmap_calc._set_log_file(str(tmp_path / 'a'))
        logging.info('first analysis')
        serial_corrmap_calc._set_log_file(str(tmp_path / 'b'), '_x')
        logging.info('second analysis')
    finally:
        serial_corrmap_calc._remove_log_handlers(root)
        for h in handlers:
            root.addHandler(h)
        root.setLevel(level)
    log_a = (tmp_path / 'a' / 'DSH.log').read_text()
    log_b = (tmp_path / 'b' / 'DSH_x.log').read_text()
    assert 'first analysis' in log_a and 'second analysis' not in log_a
    assert 'second analysis' in log_b and 'first analysis' not in log_b


def test_default_config_files_are_installed():
    """The default configuration files are package data: they must be installed with the package
    (CI installs the package without -e, so this checks the wheel)."""
    import DSH
    repo_cfg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'DSH', 'config')
    installed_cfg = os.path.join(os.path.dirname(DSH.__file__), 'config')
    expected = sorted(f for f in os.listdir(repo_cfg) if f.endswith('.ini'))
    assert expected
    missing = [f for f in expected if not os.path.isfile(os.path.join(installed_cfg, f))]
    assert missing == []


@pytest.mark.parametrize('n_proc', [1, 2])
def test_corrmaps_cli_rate_maps(tmp_path, monkeypatch, write_mifile, speckle_stack, n_proc):
    """dsh-corrmaps computes correlation maps, rate maps (in parallel with n_proc > 1: ComputeMultiproc()),
    displacements and gradients, with the options of [ratemap_parameters]."""
    meta = {'hdr_len': 0, 'shape': [6, 20, 24], 'px_format': 'f', 'fps': 1.0, 'px_size': 1.0}
    write_mifile(speckle_stack(n_img=6, shape=(20, 24)).astype(np.float32), name='images')
    Config.ExportDict(meta, str(tmp_path / 'images_metadata.ini'), section_name='MIfile')
    cfg = tmp_path / 'cfg.ini'
    cfg.write_text('[global]\nroot = ' + str(tmp_path) + '\nn_proc = ' + str(n_proc) + '\npx_per_proc = 50\n'
                   "kernel_specs = {'type':'Gauss','sigma':1.0,'cutoff':2,'padding':1}\n"
                   'lag_list = [1, 2]\n\n'
                   '[ratemap_parameters]\nq_value = 2.0\nmethod = lstsq\nfit_corr = 1\n\n'
                   '[input_1]\nmi_file = images.dat\nmeta_file = images_metadata.ini\nout_folder = cli\n')
    monkeypatch.setattr(sys, 'argv', ['dsh-corrmaps', str(cfg), '-silent', '-skip_naff'])
    serial_corrmap_calc.main()
    out = tmp_path / 'cli'
    for fname in ['_rateMap.dat', '_rateMap_rss.dat', 'RateMapsConfig.ini', '_displMap.dat',
                  '_rateMap_grad1.dat', '_displMap_grad2.dat', 'analysis_log.txt']:
        assert (out / fname).is_file(), fname
    conf = Config.Config(str(out / 'RateMapsConfig.ini'))
    assert conf.Get('ratemap_parameters', 'q_value', None, float) == 2.0
    assert conf.Get('ratemap_parameters', 'fit_corr', None, bool) is True
    rmaps = MIfile.MIfile(str(out / '_rateMap.dat'), conf.ToDict(section='ratemap_metadata')).Read()
    assert rmaps.shape == (6, 20, 24)
    assert ('RateMaps.ComputeMultiproc' if n_proc > 1 else 'RateMaps.Compute') in (out / 'analysis_log.txt').read_text()
