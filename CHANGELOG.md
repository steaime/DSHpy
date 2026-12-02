# Changelog

Notable changes to DSHpy. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `DecayRates.g2m1_strexp()` (also `RateMaps.g2m1_strexp()`): model for stretched (beta<1) or compressed (beta>1) exponential decays, `baseline + (d0-baseline)*exp(-|q*displ|^beta)` (same convention as `CorrDecay.stretched_exp()`), with its analytic inverse `invert_strexp()`. `RateMaps(..., z_profile='StrExp', beta=...)` maps relaxation rates; `g2m1_sample()` also samples it.
- `fit_corr` option of `RateMaps.Compute()`, `ComputeMultiproc()`, `ProcessMultiPixel()` and `ProcessSinglePixel()` (and of the `ratemap_parameters` section of `dsh-corrmaps`): if `True`, correlations are not inverted into displacements, but fitted directly with the model, `g(rate*tau + offset)`, by nonlinear least squares (`DecayRates.fit_rate_corr()`). With `method='lstsq'` the offset is 0, with `'linfit'` and `'lstsq_wint'` it is fitted; `'mean'` cannot be used.
- `fit_yrange=[min, max]` option, in the same functions: only fit displacements (`fit_corr=False`) or correlations (`fit_corr=True`) in this range. Either bound can be `None`.
- `DecayRates.fit_strexp_corr()` (also `RateMaps.fit_strexp_corr()`): fits correlations with a stretched or compressed exponential, finding both the rate and the exponent (`scipy.optimize.least_squares`), with bounds on the exponent (`beta_bounds`, default 0.2 to 4). Tutorial 3 shows how to use it.
- `DecayRates` module: the analysis of one correlation function, or of one time-resolved correlation c(t, t+tau) (a pixel, a region of interest, a DLS measurement), moved out of `RateMaps`, which applies it to every pixel of correlation maps. Correlations are modeled as `g(D)`, with `D(t, t+tau)` the integral of a decay rate `Gamma(t)` between t and t+tau (a velocity for flows, a relaxation rate for stretched or compressed exponentials). The models (`g2m1_parab()`, `g2m1_affine()`, `g2m1_strexp()`, `g2m1_sample()`), their inversion (`invert_monotonic()`, `invert_strexp()`), the finite integrals of the rate (`compute_displ_multilag()`), the fits (`fit_rate_corr()`, `fit_strexp_corr()`) and the Monte-Carlo functions (`log_prior_corr()`, `log_likelihood_corr()`, `log_posterior_corr()`, `corr_std_calc()`) moved there unchanged; `RateMaps` still exposes them (`RateMaps.g2m1_parab` is `DecayRates.g2m1_parab`). New functions:
  - `corr_model()`, `corr_inverter()` and `invert_corr()`: the model of a `z_profile`, its inverse, and the conversion of correlations into displacements in one call.
  - `fit_rate_displ()`: rate from a linear fit of displacements as a function of the delay (methods `'linfit'`, `'lstsq'`, `'lstsq_wint'`, `'mean'`, as in `RateMaps`).
  - `rate_timetrace()`: rate as a function of time from correlations `[lag, time]`, fitted time by time (quasi-stationary dynamics), with the selection of delays and the options of `RateMaps.Compute()`, which now uses it for every pixel. Optional image times, for non-uniform sampling. `signed_timetrace()` arranges correlations `[lag, time]` with signed delays, as `CorrMaps.GetCorrTimetrace(lagFlip='BOTH')`, and `tune_lag_mask()` selects the delays to fit.
  - `fit_rate_regularized()`: rate as a function of time fitted at all times at once, by least squares regularized with a penalty on the roughness of the rate. It does not assume quasi-stationary dynamics. With `fit_corr=True` (default) it fits the correlations (nonlinear least squares), otherwise the displacements (linear least squares, `fit_rate_integrals()`). `integral_operator()` gives the sparse matrix of the finite integrals of the rate.
  - `mc_sample_rates()`: Monte-Carlo sampling of the rate as a function of time (under development), the body of `RateMaps.MCsamplePixel()` without the maps.
  - `corr_from_rate()`: correlations predicted from a rate as a function of time (forward model), also with non-uniform image times.
- `ROIproc.ComputeRates()`: decay rate as a function of time from a cI file of `doDLS()` (time-resolved correlations of one ROI), with `DecayRates`: time by time (quasi-stationary dynamics, also with non-uniform image times) or, with `regularized=True`, at all times at once. It saves one file per cI file (`cI_ROI000_e00.dat` -> `rate_ROI000_e00.dat`) with the rate, `corr_rms` (rms difference between the correlations and those predicted by the rate: larger than the noise where the model, or the quasi-stationary assumption, does not hold) and the results of the fits. The method `ROIproc.ComputeRates(folder_path)` does it for every cI file of a folder, as `AverageG2M1()`.
- Tutorial 5: synthetic example of SLS background correction (dark and optical background), which runs without the SLS data that are not distributed yet.
- Sample data of tutorial 7 (DLS with a commercial ALV goniometer), in `tutorials/data/DLS`: correlation functions at 4 angles, 5 repetitions each (`DLS_200nm*.ASC`). Tutorial 7 now runs as it is.
- `out_folder` option of `DLSfuncs.merge_results()`: folder where the figure `CorrFunctions_exp.png` is saved (default: the folder of the input files, as before). Tutorial 7 saves it in `tutorials/output/tutorial7`.
- `MIstack` can be loaded from one single MIfile holding the whole stack, as written by `MIstack.Export()` or `MIstack.CoarseGrain()` with `merge=True`: `MIstack(merged_fname, Load=True)` (metadata from `<merged_fname without extension>_metadata.ini` by default) or `MIstack(merged_mifile, Load=True)`. The `stack_shape` and `idx_list` keys of the metadata give the number of MIfiles, the images per MIfile and the lag indexes; each MIfile of the stack reads its own part of the file (new method `MIstack.LoadMergedFile()`). `Config.RemoveOption()` removes a key from a section.
- `CorrMaps.LoadCoarseGrained()` (class `CorrMaps.CoarseGrainedCorrMaps`): loads correlation maps coarse-grained with `MIstack.CoarseGrain()`, one merged file (`merge=True`, read with `MIstack(merged_fname, Load=True)`) or a folder, to read them like `CorrMaps` and compute `RateMaps` from them (also with `ComputeMultiproc()` and `RateMaps.LoadFromConfig()`). Their frames are `img_step * bin_t * zRange step` images apart, where `img_step` is the image step of the coarse-grained maps (`imgRange[2]` of `CorrMaps`), read from their `CorrMapsConfig.ini` (argument `corrmaps_config`, or found through `source_folder`, see below) or given as `img_step`; if it is unknown, 1 is assumed, with a warning. Rate maps are written next to the coarse-grained maps, or in `outFolder`, which cannot hold the configuration of other correlation maps.
- `MIstack.CoarseGrain()` records the folder of the maps it coarse-grains (`source_folder`, section `[CoarseGrain]` of the metadata).

### Changed
- `VelMaps` is renamed `RateMaps` (module `DSH.RateMaps`, class `RateMaps`), since it also maps relaxation rates. Code using `from DSH import VelMaps` must be updated. Tutorial 3 is now `tutorial3_ratemaps.ipynb`, with a section on `fit_corr` and `fit_yrange`.
- Output files and configuration sections of `RateMaps` are renamed: `_vMap*.dat` -> `_rateMap*.dat` (also `_rateMap_metadata.ini`, `_rateMap_grad*.dat`, ...), `VelMapsConfig*.ini` -> `RateMapsConfig*.ini`, `[velmap_parameters]` -> `[ratemap_parameters]` (also in the configuration files of `dsh-corrmaps`), `[velmap_metadata]` -> `[ratemap_metadata]`. Folders and configuration files written with the old names are still read, with a warning.
- `RateMaps.ComputeMultiproc()` is redesigned: each process gets a block of pixels and a description of the analysis, loads its own correlation maps and saves its own partial file, and `AssembleMultiproc()` writes the same files as `Compute()` (and removes the partial files, unless `cleanup=False`). Both return the rate maps [time, pixel], like `Compute()`. `px_per_chunk` is optional. Scripts calling it must protect their main code with `if __name__ == '__main__':` on Windows and macOS.
- `RateMaps.RefineMC()` is flagged as under development: it warns (`UserWarning`) that it does not work yet, and its docstring lists the known problems.
- `RateMaps.LoadFromConfig()` and `dsh-corrmaps` also read `z_profile`, `beta`, `fit_corr` and `fit_yrange` from the configuration file (`z_profile` was ignored: maps were always computed with the parabolic profile).
- The `d0` and `baseline` arguments of `g2m1_parab()` and `g2m1_affine()` were ignored: the models now go from `d0` (zero displacement) to `baseline`. This changes `RateMaps.MCsamplePixel()` and `RefineMC()`, where d0 and baseline were sampled but had no effect on the likelihood. With the default values (1 and 0) nothing changes.
- An unknown `method` raises `ValueError` (it was silently treated as `'mean'`); so do an unknown `z_profile` and `beta <= 0`, when `RateMaps` is created.
- The sample files of the test suite moved from `DSH/test` to `tests/data`.
- `SharedFunctions.PixelCoordGrid()`: the pixel in row i and column j has coordinates (j, i) (minus the center), with a pitch of 1 pixel. It used `np.linspace(0, N, N)`, a pitch of N/(N-1), which also moved the center by center/N (half a pixel for a beam at (256, 256)). **Results change slightly**: SALS ROIs (and their q, about 0.2% lower on 512x512 images), `radialAverage()`, `FindAzimuthalExtrema()`, `ProbeLocation2D()`.
- `MIstack.GetValues()` and `CorrMaps.GetCorrValues()` default to `lagFlip=False` (correlation between t and t+tau, as `GetCorrTimetrace()`); `None` used to mean flipped (t-tau and t).
- `SALS.GenerateROIs()` with a raw integer mask uses its labels as ROIs (one per label, 0 to max), with coordinates [r, a, dr, da] spanning the radii and angles of their pixels. It used to rebuild annuli and sectors from those ranges, crossing every range of radii with every range of angles (3 annuli gave 9 ROIs).
- `RateMaps`: `RateMapsConfig.ini` also contains the configuration of the correlation maps, so that `LoadFromConfig()` loads everything from it.
- `CorrMaps.GetConfiguration()` returns the configuration that `ExportConfiguration()` writes.
- When the optical background has no photodiode data, `ROIproc.doSLS()` (and `SALS.doSLS()`) with `norm_PDdata=True` subtracts it as measured, instead of returning `-inf` (division by zero).
- Tutorial 3 is restructured around the decay rate `Gamma(x, y, t)`: constant rate (fits of the correlations, or inversion and linear fit of displacements); rate varying in time (quasi-stationary analysis, how its failure shows, regularized fit of all times at once); rate varying in space and time (rate maps of a moving dynamic heterogeneity, with `Compute()` and `ComputeMultiproc()`); Monte-Carlo refinement (under development) at the end.
- `RateMaps.MCsamplePixel()` uses the model of the `RateMaps` object (`z_profile`, `beta`), instead of always the parabolic profile.
- `invert_monotonic()` inverts arrays of any shape (vectorized).
- `RateMaps.ProcessMultiPixel()` no longer modifies a correlation timetrace given as `corrTT`.

### Removed
- `LOUANNE_SALSanalysis.ipynb`, a personal analysis notebook.
- `DSH/.git`, a nested git repository left in the package folder in 2020 (one commit, of files that are in the history of this repository).
- `RateMaps.Compute_OLD()`, dead code (it raised an error on its first line).

### Fixed
- `RateMaps` (`VelMaps`) computed rates `step**2` times too small from correlation maps computed every `step` images (`imgRange` with a step other than 1): time delays were converted from images to seconds with the frame rate of the correlation maps, divided by the step once more.
- `RateMaps` without the maps of lag 0 (`CorrMap_d0.dat`, not saved with `CorrMaps.Compute(save_autocorr=False)`) took the shortest negative lag as lag 0, and set its correlations to 1: with `signed_lags=True` they were fitted as zero displacement (rates about 20% off on model maps).
- Every `MIfile` read from metadata written by `MIstack.Export()`, `MIfile.CoarseGrain()` or `MIstack.CoarseGrain()` (with `endian = `) logged a warning (`MIfile endianness "None" not recognized`).
- Pixels decorrelating before the first lag (no correlation above the cutoffs) got a rate of 0 with `method='lstsq'`, as if they did not move; they now get NaN, as with `'linfit'`. With `method='mean'`, the zero-lag point gave infinite rates (with `signed_lags=True`, or with one lag only).
- With `method='linfit'` and a single lag time, one NaN intercept at a previous time made all later ones NaN for that pixel.
- `g2m1_parab()` gave NaN at zero displacement (instead of 1).
- `MIstack.GetTimetrace()` (and `CorrMaps.GetCorrTimetrace()`) raised `IndexError` on a stack of one MIfile: it read the number of images from the second MIfile.
- `MIstack.GetMIfile(0)` returned `None` instead of the first MIfile.
- `RateMaps.ComputeMultiproc()` failed on Windows (`TypeError: cannot pickle 'BufferedReader' instances`: the processes got the `RateMaps` object and open output files), left out the last `n_pixels % numProcesses` pixels, and failed when assembling the output (`AssembleMultiproc()` called without its file name).
- `ROIproc.doSLS()` (also `SALS.doSLS()`) with raw dark and optical backgrounds (`'Iavg_raw'`) subtracted the dark from the stored optical background in place, once more at every time and ROI: the correction drifted along the analysis, and repeated analyses gave different results.
- `ROIproc.GetExptimes()` corrected exposure times by 0.01 ms whatever the correction factor set with `SetExptimeCorrFactor()`; the correction of the averaged backgrounds (`'Iavg'`) skipped the first exposure time.
- `RateMaps.Compute(tRange=...)` divided the frame rate stored in the object by the time step of `self.tRange` at every call: the output maps had the wrong frame rate, and so had the rates of later calls.
- A `RateMaps` that failed to initialize closed the correlation maps it was given.
- `RateMaps.LoadFromConfig()` always failed (`AssertionError: Source dict missing required keys`): the configuration file of the rate maps had no configuration of the correlation maps. Files written before are still read, with `CorrMapsConfig.ini` from the same folder.
- `ROIproc.ROIEval()` dropped the last ROI (labels are 0-based); it gives NaN for empty ROIs.
- `ROIproc.BinaryToIntegerMask()` failed with more than 127 ROIs (labels had the int8 type of the masks), and `ROIAverage()` found no ROI with int8 labels up to 127 (127+1 overflowed).
- `MIstack.GetValues()` with `lagFlip=True` and `zStep > 1` (correlation maps computed every few images) returned NaN for valid image pairs at early times. This adds data to `RateMaps` fits (`lagFlip='BOTH'`) of such maps.
- `PostProcFunctions.radialAverage()` and `azimuthalAverage()`: one NaN pixel made every bin NaN; `stddev=True` gave the spread around the mean of the whole image instead of each bin; `radialAverage()` returned `nbins+1` values when pixels were at angle pi; `azimuthalAverage(steps=True)` failed. They are also about 50 times faster.
- `NonAffMaps`: the 'Gauss' smoothing kernel had axes (y, x, t) instead of (t, y, x): the smoothing in time was applied along x. (`sigma_xy`, `sigma_z` are still the 1/e half-widths.)
- `ROIproc.doSLS()`: a background with `PDdata=[Iin, None]` crashed when exporting the configuration; with `verbose > 1`, `norm_PDdata=True` and `opt_resc_trans=False`, a debug message raised `NameError`.
- The default configuration file of `dsh-corrmaps` gave the velocity map options as `qValue`, `signedLags`, `consecOnly`, `maxHoles`, `maskOpening`, which were ignored (default values were used): they are now `q_value`, `signed_lags`, ...
- `RateMaps.MCsamplePixel()`, `RefineMC()` and `DecayRates.mc_sample_rates()` failed in emcee (`ValueError`: walkers not linearly independent) when a prior average was 0, e.g. the baseline: all walkers started at 0. Where the prior average is 0, the walkers now spread by `init_gauss_ball` times the prior standard deviation (`DecayRates.mc_start_positions()`); elsewhere they start as before.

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
