"""Configuration of the documentation of DSHpy (Sphinx).

To build it locally: python -m pip install -e ".[docs]", then python -m sphinx -b html docs docs/_build/html
Read the Docs builds it with the same configuration (see .readthedocs.yaml).
"""
import glob
import os
import shutil

import DSH

project = 'DSHpy'
author = 'Stefano Aime'
copyright = '2020-2026, Stefano Aime'
release = DSH.__version__
version = release

extensions = [
    'myst_nb',                      # Markdown pages and Jupyter notebooks
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',          # numpy-style docstrings
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
]

exclude_patterns = ['_build', '**.ipynb_checkpoints']
# headings of the notebooks may skip levels (e.g. # then ###)
suppress_warnings = ['myst.header']

# API reference: one page per module (api.rst), with the functions and classes of the module
autosummary_generate = True
autodoc_default_options = {'members': True, 'member-order': 'bysource'}
napoleon_google_docstring = False
napoleon_numpy_docstring = True
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable', None),
}

# Tutorials: the notebooks of the tutorials folder, copied here at each build, are shown with the outputs
# saved in them (they are not executed: some take minutes, and they are run by the tests workflow)
nb_execution_mode = 'off'
_docs_folder = os.path.dirname(os.path.abspath(__file__))
_nb_folder = os.path.join(_docs_folder, 'tutorials')
os.makedirs(_nb_folder, exist_ok=True)
for _nb in glob.glob(os.path.join(_docs_folder, os.pardir, 'tutorials', '*.ipynb')):
    shutil.copy2(_nb, _nb_folder)

html_theme = 'furo'
html_title = 'DSHpy ' + release
