# Changelog

Notable changes to DSHpy. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.1] - 2026-11-30

First version with a changelog. It also includes the work done since 1.0 (2023-2026), listed here only in short: averaging of g2-1 on arbitrary intervals and in parallel; correlation maps with `save_tRange`; `ROIproc.CalcCorrelation()`; subpixel drift correction; background and exposure time corrections; custom image times; DLS analysis (`DLSfuncs`); coarse-graining of correlation maps and stretched-exponential fits.

### Added
- `pyproject.toml` (replaces `setup.py`): installation with `pip install`, optional dependency groups `mcmc`, `postproc`, `dls`, `all` and `test`.
- Commands `dsh-corrmaps` and `dsh-sals`, installed with the package (batch correlation and velocity maps, batch SALS analysis).
- `ImgFilters`: removal of smooth intensity envelopes (e.g. slowly evolving fringes) from speckle images, with diagnostics and calibration of the averaging window.
- `CorrDecay`: the correlation decay analysis (coarse-graining of correlation maps, stretched-exponential fits, diagnostic plots, `correlation_decay_analysis()`), moved out of `PostProcFunctions`, which still exposes it ([#3](https://github.com/steaime/DSHpy/pull/3)).
- `SharedFunctions.ImportOptional()`: imports an optional package, or raises an `ImportError` saying how to install it ([#3](https://github.com/steaime/DSHpy/pull/3)).
- `SharedFunctions.IntegerOverflowWarning`, raised where integer arithmetic on pixel values may overflow.
- Test suite (pytest) on synthetic speckle data, and continuous integration (GitHub Actions): tests on Linux, Windows and macOS with Python 3.9 to 3.14, with the oldest supported numpy, scipy and matplotlib, and with all optional packages (coverage report); `ruff` linting; build of the sdist and wheel, checked with `twine` ([#2](https://github.com/steaime/DSHpy/pull/2)).
- `CITATION.cff`, this changelog, and README sections on usage, modules, tutorials and citing DSHpy ([#4](https://github.com/steaime/DSHpy/pull/4)).

### Changed
- MIfiles return pixels in their native type (e.g. uint8 for 8-bit images) instead of int32/float64: about 50x faster and 4x less memory for 8-bit images. Products and squares of images are computed in float64.
- Requires Python 3.9 or newer; numpy, scipy and matplotlib are declared dependencies.
- License stated as GPL-3.0-or-later (SPDX).
- Importing `serial_SALSanalysis` no longer runs the analysis.
- Every module logs through its own logger (`DSH.CorrMaps`, `DSH.VelMaps`, ...) instead of the root logger, and DSHpy no longer configures logging by itself: before, its first message ran `logging.basicConfig()`, so a later `logging.basicConfig()` in the user's code did nothing. Warnings printed by default no longer start with `WARNING:root:` ([#3](https://github.com/steaime/DSHpy/pull/3)).
- Optional packages (emcee, pandas, astropy, scikit-image, cvxpy) are imported only by the functions that need them: importing DSHpy no longer prints warnings when they are missing ([#3](https://github.com/steaime/DSHpy/pull/3)).
- Without emcee or pandas, `VelMaps.MCsamplePixel()` and `VelMaps.RefineMC()` raise `ImportError` instead of returning `None`; without scikit-image, `PostProcFunctions.DownsampleImage()` exists and raises `ImportError` when called ([#3](https://github.com/steaime/DSHpy/pull/3)).
- "Created folder" messages are logged (level INFO) instead of printed; missing-file warnings of `VelMaps` are logged instead of printed ([#3](https://github.com/steaime/DSHpy/pull/3)).
- Tutorials are in the `tutorials` folder: they read their input data in `tutorials/data` and write their results in `tutorials/output`, no longer in the package folder. Tutorial 3 (velocity maps) runs on synthetic correlation maps, generated in the notebook ([#4](https://github.com/steaime/DSHpy/pull/4)). Tutorials 4 and 6 and the DLS part of tutorial 5 run on data now distributed in `tutorials/data` (the DLS images keep 1 pixel out of 3, see `tutorials/data/README.md`); the SLS part of tutorial 5 and tutorial 7 say which data they need, not distributed yet. Tutorials 1 and 6 run again with the current code. ([#7](https://github.com/steaime/DSHpy/pull/7))

### Removed
- The `example*` notebooks, which needed experimental data that are not distributed with DSHpy, and `tutorial1_corrmaps.ipynb`, an obsolete tutorial (replaced by tutorials 1 and 2 in 2020) that had been added back by mistake ([#4](https://github.com/steaime/DSHpy/pull/4)).
- Files written by tutorials 1 and 2 in `DSH/test`, which now only has the files used by the test suite. ([#7](https://github.com/steaime/DSHpy/pull/7))

### Fixed
- With NumPy 2, `Config` wrote NumPy numbers as `np.int64(5)`, which could not be read back (e.g. by `MIfile.MergeMIfiles()`).
- With NumPy 2.5, `ValueError: setting an array element with a sequence` in `VelMaps.Compute()` with the default method (`'lstsq'`), and wherever single pixels were read: `MIfile.GetTimetraces()`, `CorrMaps.GetCorrTimetrace()` and `MIstack.GetTimetrace()` for one pixel, `VelMaps.ProcessSinglePixel()` ([#4](https://github.com/steaime/DSHpy/pull/4)).
- With NumPy 2.5, `TypeError: only 0-dimensional arrays can be converted to Python scalars` in `ROIproc.FindCrosscorrPeak()` with `SubpixelMethod='overlap'`, also used by `ROIproc.doDLS()` with `drift_method='overlap'` ([#6](https://github.com/steaime/DSHpy/pull/6)).
- With NumPy 2, `MIfile.GetImage()` with a negative index (the Nth last image) failed with `OverflowError: Python integer -1 out of bounds for uint64` ([#6](https://github.com/steaime/DSHpy/pull/6)).
- `VelMaps.g2m1_parab()` warned on NaN displacements (image pairs beyond the last image) ([#4](https://github.com/steaime/DSHpy/pull/4)).
- `PostProcFunctions.ProbeLocation2D()` (without `coords`), `radialAverage()` and `FindAzimuthalExtrema()` failed with `NameError`/`AttributeError` since February 2023 ([#2](https://github.com/steaime/DSHpy/pull/2)).
- `DLSfuncs.merge_results()` crashed with `TypeError` on a file with the wrong number of points, instead of skipping it ([#3](https://github.com/steaime/DSHpy/pull/3)).
- `NonAffMaps` used `scipy.ndimage` without importing it ([#3](https://github.com/steaime/DSHpy/pull/3)).
- `dsh-corrmaps` wrote all logs to the first output folder, and crashed on runs with only the non-affine step.
- `dsh-corrmaps` crashed on every run that computes correlation maps (`AttributeError: 'dict' object has no attribute 'Padding'`): it passed the `kernel_specs` of the configuration file to `CorrMaps`, which takes a `Kernel` object since 2020. `kernel_specs` is given as in the default configuration file (`sigma` and `cutoff`: the kernel extends `int(sigma*cutoff)` pixels on each side of its center) or as written by `Kernel.ToDict()` (with `shape`) ([#6](https://github.com/steaime/DSHpy/pull/6)).
- `VelMaps.CalcDisplacements()` and `CalcGradients()` failed after `VelMaps.Compute()` (`OSError: Configuration file ..._vMap_metadata.ini not found`), so `dsh-corrmaps` with `n_proc = 1` stopped after the velocity maps: only `AssembleMultiproc()` wrote the metadata of the velocity maps as [time, row, column]. `Compute()` now writes it as well when it computes whole maps ([#6](https://github.com/steaime/DSHpy/pull/6)).
- `ROIproc.LoadFromConfig()`, also used by `SALS.LoadFromConfig()` and `dsh-sals`, failed with `TypeError` on configuration files without `[ImgTimes]` or `[ExpTimes]`. As in `ROIproc()`, image times are now computed from the fps of the MIfile, and one exposure time (1) is assumed ([#6](https://github.com/steaime/DSHpy/pull/6)).
- `SALS.LoadFromConfig()` failed with `TypeError` without `SALS.raw_mask`, which is optional (all pixels are used) ([#6](https://github.com/steaime/DSHpy/pull/6)).
- `ROIproc` and `SALS` without image times computed them from the fps with one time too many for some numbers of images and fps (e.g. 11 times for 10 images at 3 fps), and the DLS output `imgTimes.dat` had an extra line ([#6](https://github.com/steaime/DSHpy/pull/6)).
- `SALS.doDLS()` always failed with `TypeError: doSLS() got multiple values for keyword argument 'export_config'`, also when run from a configuration file (`dsh-sals`) ([#6](https://github.com/steaime/DSHpy/pull/6)).
- `ROIproc.RunFromConfig()`, also run by `ROIproc.LoadFromConfig(..., runAnalysis=True)`, resolved a relative `out_folder` from the working folder instead of the folder of the configuration file (as the other paths), and logged `unknown analysis type DLS` after every DLS analysis. ([#7](https://github.com/steaime/DSHpy/pull/7))
- `ROIproc` crashed when saving results if image times were a list, e.g. `[ImgTimes] values` in a configuration file. ([#7](https://github.com/steaime/DSHpy/pull/7))
- `CorrMaps`: pairs of images beyond the last one correlated with the last image instead of being NaN; `cropROI=None` with an unpadded kernel crashed.
- `Kernel`: 'flat' kernels failed; kernels shared their default convolution options.
- `SharedFunctions.BisectSorted()` failed on Python < 3.10; `MIfile` failed with float file offsets.

## 1.0 and earlier

Versions 0.0.1 (2020-05-28) to 1.0 (2023-06-09) were not tagged: their numbers were set in `setup.py`. See the git history.

[1.1]: https://github.com/steaime/DSHpy/releases/tag/v1.1
