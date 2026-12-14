# Contributing to DSHpy

Bug reports, questions and suggestions are welcome as [GitHub issues](https://github.com/steaime/DSHpy/issues).
Changes to the code are proposed as pull requests to the `master` branch.

## Setting up

From a clone of the repository, install the package in editable mode, with the test dependencies (and the
documentation ones, to build the documentation):
```
python -m pip install -e ".[test,docs]"
```
The package is published as `dshpy` and imported as `DSH`.

## Checks

GitHub Actions runs these checks on every pull request (`.github/workflows/tests.yml`); to run them locally, from
the root of the repository:

| Check | Command |
|---|---|
| tests (see [tests/README.md](tests/README.md)) | `python -m pytest` |
| linter (rules in `[tool.ruff]` of `pyproject.toml`) | `python -m pip install ruff`, then `ruff check` |
| tutorials (every cell runs without errors) | `python -m pip install nbmake`, then `python -m pytest --nbmake tutorials/` |
| documentation | `python -m sphinx -b html docs docs/_build/html` |

A bug fix comes with a test that fails without the fix (see "Adding a test" in [tests/README.md](tests/README.md)).

## Coding style

New code follows the style of the existing code:

- single quotes for strings; `'...'.format()` or `+ str()`, no f-strings;
- CamelCase names for public functions and methods (`ComputeRates()`, `GetImage()`); mathematical functions at
  module level are snake_case (`CorrModels.g2m1_parab()`);
- numpy-style docstrings (`Parameters` and `Returns` sections); American spelling;
- logging through the logger of the module (`logger = logging.getLogger(__name__)`), never `print()` or the root
  logger.

Untouched code is not restyled (e.g. to remove trailing whitespace): it would only add noise to the history.

## Changelog and version notes

Every change visible to users gets an entry in `CHANGELOG.md`, under `## [Unreleased]` (sections Added, Changed,
Fixed, Removed, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)). When a fix changes a
documented behavior, the docstring says so with the last version that had the bug, e.g. "Up to version 1.2, the
shortest exposure time exceeding the threshold was selected".

## Deprecations

A function, option or command-line flag that is renamed or removed keeps working, with a `DeprecationWarning`
(or a warning in the log, for the command-line scripts), for at least one minor version before it is removed: for
example, `-skip_vmap` of `dsh-corrmaps` still works in 1.2, as an alias of `-skip_rmap`. Changes that cannot keep
the old behavior are listed in the changelog, with what to change in scripts.

## Tutorial data

The tutorials read their input data in `tutorials/data` (described in
[tutorials/data/README.md](tutorials/data/README.md)), and write their results in `tutorials/output`, which git
ignores. Large images are reduced before they are added to the repository, by keeping 1 pixel out of N along both
axes (no binning: each pixel kept has its original time series), with `px_size = N` in their metadata; the
notebook divides pixel coordinates of the original images by `GetPixelSize()`, and `tutorials/data/README.md` says
how much the results differ from those of the original images.

## Releasing a version

1. On a branch, set the version and its date in `DSH/__init__.py` (`__version__`), `CITATION.cff` (`version`,
   `date-released`) and `CHANGELOG.md` (rename `## [Unreleased]` to `## [<version>] - <date>`, add a new empty
   `## [Unreleased]` and the link of the version at the end of the file), then merge it into `master` with a pull
   request. The tests check that the three agree.
2. Tag the merge commit and push the tag:
   ```
   git checkout master
   git pull
   git tag -a v1.3 -m "DSHpy 1.3"
   git push origin refs/tags/v1.3
   ```
   (`refs/tags/` makes sure that the tag is pushed, even if a branch has the same name.)
3. The tag runs `.github/workflows/release.yml`: it checks that the tag, the version and the dates agree, builds
   the sdist and wheel, creates the GitHub release with the notes of the version from the changelog, and
   publishes the package on PyPI. Zenodo archives the release and gives it a DOI of its own. The DOI in
   `CITATION.cff` and in the README covers all versions: it does not change.

If the date changes before the tag is pushed, change it in both `CITATION.cff` and `CHANGELOG.md`.
