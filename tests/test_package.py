"""Package-wide behavior: imports are silent, optional dependencies are only needed
by the functions that use them, log records come from per-module loggers, and the version
is the same in the package, CITATION.cff and CHANGELOG.md."""
import logging
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from DSH import Config
from DSH import DLSfuncs
from DSH import PostProcFunctions as PPF
from DSH import SharedFunctions as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPTIONAL_PACKAGES = ['astropy', 'skimage', 'cvxpy']

# Run in a fresh interpreter, where DSH is not imported yet. Setting sys.modules[name] = None
# makes `import name` fail, as if the package was not installed.
_IMPORT_ALL = '''
import contextlib, importlib, io, logging, pkgutil, sys
for name in {blocked!r}:
    sys.modules[name] = None
import numpy, scipy, matplotlib.pyplot  # imported first: their own messages are not under test
import DSH
out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    for mod in pkgutil.iter_modules(DSH.__path__):
        importlib.import_module('DSH.' + mod.name)
assert out.getvalue() == '', 'output when importing DSH modules: ' + repr(out.getvalue())
from DSH import Config
Config.LoadConfig(None)  # logs a warning
assert logging.getLogger().handlers == [], 'DSH configured the root logger'
print('ok')
'''


def test_imports_are_silent_without_optional_packages(tmp_path):
    """Regression: modules logged a warning for each missing optional package at import, and
    the first message logged on the root logger configured it (logging.basicConfig)."""
    code = _IMPORT_ALL.format(blocked=OPTIONAL_PACKAGES)
    res = subprocess.run([sys.executable, '-c', code], cwd=str(tmp_path),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == 'ok'


def _read_repo_file(fname):
    fpath = os.path.join(REPO_ROOT, fname)
    if not os.path.isfile(fpath):
        pytest.skip(fname + ' not found: tests run outside the repository')
    with open(fpath, encoding='utf-8') as fin:
        return fin.read()


def test_version_and_release_date_agree():
    """DSH.__version__, CITATION.cff and the latest version of CHANGELOG.md are the same, with the same release
    date (the release workflow checks them again against the tag)"""
    import DSH
    cff = _read_repo_file('CITATION.cff')
    changelog = _read_repo_file('CHANGELOG.md')
    latest = re.search(r'^## \[([^\]]+)\] - (\d{4}-\d{2}-\d{2})', changelog, re.M)
    assert latest is not None, 'CHANGELOG.md has no section "## [<version>] - <date>"'
    assert latest.group(1) == DSH.__version__
    assert re.search(r'^\[' + re.escape(DSH.__version__) + r'\]: https://', changelog, re.M), 'no link to the release'
    assert re.search(r'^version:\s*"' + re.escape(DSH.__version__) + r'"\s*$', cff, re.M)
    assert re.search(r'^date-released:\s*"' + latest.group(2) + r'"\s*$', cff, re.M)


def test_log_records_come_from_module_loggers(caplog):
    with caplog.at_level(logging.WARNING, logger='DSH'):
        Config.LoadConfig(None)
    assert [r.name for r in caplog.records] == ['DSH.Config']


def test_import_optional_error_message():
    with pytest.raises(ImportError, match=r'Foo\(\) needs the optional package nosuchpkg.*'
                                          r'pip install nosuchpkg.*dshpy\[postproc\]'):
        sf.ImportOptional('DSH_no_such_module', 'nosuchpkg', 'postproc', 'Foo()')
    assert sf.ImportOptional('DSH.Config', 'DSH', '', '') is Config


def test_downsample_image_without_scikit_image(monkeypatch):
    for name in ['skimage', 'skimage.transform']:
        monkeypatch.setitem(sys.modules, name, None)
    assert PPF.DownsampleImage([[1.0]], 1) == [[1.0]]  # nothing to do: works without it
    with pytest.raises(ImportError, match='scikit-image'):
        PPF.DownsampleImage([[1.0, 2.0], [3.0, 4.0]], 2)


def test_image_convolve_without_astropy_uses_scipy(monkeypatch, caplog):
    for name in ['astropy', 'astropy.convolution']:
        monkeypatch.setitem(sys.modules, name, None)
    img = np.ones((9, 9))
    kernel = np.ones((3, 3))
    with caplog.at_level(logging.WARNING, logger='DSH'):
        res = PPF.ImageConvolve(img, kernel)
    np.testing.assert_allclose(res, 1.0)  # normalized convolution of a constant image
    assert 'astropy' in caplog.text


def test_pseudo_contin_without_cvxpy(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cvxpy', None)
    with pytest.raises(ImportError, match=r'pseudo_contin\(\).*cvxpy.*dshpy\[dls\]'):
        DLSfuncs.pseudo_contin({})
