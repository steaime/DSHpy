# DSHpy test suite

Automated tests built on [pytest](https://docs.pytest.org). All data are generated
synthetically in temporary folders, so the suite runs in a few seconds and needs no
experimental dataset (a couple of tests also read the small samples in `tests/data/`).

## Running

From the repository root, after installing the package with its test dependencies
(`python -m pip install -e ".[test]"`):

```powershell
python -m pytest
```

Useful variants:

```powershell
python -m pytest tests/test_mifile.py          # one file
python -m pytest -k corrmaps                   # tests whose name matches
python -m pytest -x -vv                        # stop at first failure, verbose
```

The tests import the installed `DSH` package: without the `pip install` above they fail
with `ModuleNotFoundError: No module named 'DSH'`.

## Continuous integration

On every push to `master`, on every pull request and once a week, GitHub Actions
(`.github/workflows/tests.yml`) runs:

- the test suite on Linux and Windows with Python 3.9 to 3.14 (latest numpy, scipy,
  matplotlib), on macOS with Python 3.12, with the oldest supported numpy, scipy and
  matplotlib (Python 3.9), and with all optional dependencies (with a coverage report);
- `ruff check` (rules and files in `[tool.ruff]` of `pyproject.toml`);
- the build of the sdist and wheel, checked with `twine check --strict`;
- every tutorial notebook (`pytest --nbmake tutorials/`), which fails if a cell raises an error;
- the documentation (`sphinx`, see `docs/conf.py`).

CI installs the package without `-e` and runs `pytest` (not `python -m pytest`, which
would import `DSH` from the repository folder), so the tests run on the package as users
install it. To run the linter locally: `python -m pip install ruff`, then `ruff check`.

## What is covered

| File | Module(s) | What is checked |
|---|---|---|
| `test_mifile.py` | `MIfile` | write/read round-trip for 8/16-bit, float, double; crop ROI and z-range; negative image indexes; time traces of single pixels; header and gap bytes; export; merge; coarse-graining (with NaNs) against a numpy reference; reads with steps, crops, headers, gaps and endianness (output allocated once, rows of an x-crop read at once), offsets and sizes as Python ints; image indexes out of the file raise `IOError` (also in a merged stack), an empty range gives no image; exported files have the native byte order and none of the keys of their source file; failed reads release the file; `WriteBinary()` with a header; integer coarse-graining rounded; writes in chunks give the same bytes; overflow checks in chunks |
| `test_mistack.py` | `MIstack` | `CoarseGrain()` on a stack whose pixel values encode lag and image index: lags in numeric order (whatever the order the MIfiles were loaded in) and time bins in time order, with 1 or 4 threads (the first chunk of time bins made to finish last), with and without `merge`, with binning along time and lags and a `zRange` with step; `stack_shape` and `idx_list` of the merged file; stacks loaded from one merged MIfile (written by `Export()` or `CoarseGrain()` with `merge=True`, from a filename, a `pathlib.Path` or an MIfile object): MIfiles, lag indexes, images, pixel values and time traces as the original stack, header and gap bytes, no `idx_list` (warning), inconsistent metadata rejected, files exported from them do not inherit `stack_shape`, exported metadata have no `filename` of the source (unless given), a file without `stack_shape` is a stack of one MIfile; `GetMIfile()` of the first MIfile and out of range; `GetTimetrace()` on a stack of one MIfile; `GetValues()` layout [pixel, lag, time] and data type (float32 when exact, float64 for averages on masks); image indexes out of range raise `IOError` (merged stacks, masks); `GetValues()` on MIfiles that are not open, files released after an error; stacks created without MIfiles do not share their list; integer lag averages of `CoarseGrain()` rounded |
| `test_imgfilters.py` | `ImgFilters` | envelope estimation (masked normalized convolution, Gaussian attenuation of a sinusoid, dark offset); envelope removal flattens images and leaves masked pixels untouched; `full`/`fluct` modes; drifting fringes on frozen speckles: spurious decay of the ROI correlation removed; sliding-window averaging of envelopes on images i-N...i+N (constant and Gaussian weights, truncation at the stack ends); averaging-window calibration (frozen vs independent speckles, noise variance vs measured structure function, Gaussian weights for drifting envelopes); diagnostics (speckle size, multiplicative vs additive modulation); MIfile round trip (uint8 output, clipping, coarse-grained envelope file, metadata) |
| `test_kernel_corrmaps.py` | `Kernel`, `CorrMaps` | kernel normalization/symmetry; convolution edge normalization; separable convolution (`Kernel.Convolve()`) equal to `convolve2d`; correlation maps on synthetic speckle: identical frames give 1, independent speckles give ~0, intensity rescaling is irrelevant, contrast d0 ~ 1; image pairs beyond the last image are NaN; reload from `CorrMapsConfig.ini`; time trace of a single pixel; `GetCorrValues()` not flipped by default, flipped values with correlation maps every 2 images; merged coarse-grained files read with `MIstack(merged_fname, Load=True)`; `CorrMaps.CoarseGrain()`: frames, pixels and lags of the coarse-grained maps against numpy block averages, d0 never averaged with other lags, `keep_original=False` (source maps deleted, configuration kept, written in both logs), reload with `LoadFromConfig()` and `Compute()` of coarse-grained maps from the images, `RateMaps` on coarse-grained maps; valid convolution of images smaller than the kernel (`ValueError`); `trim_endNaNs` with an image step, `save_tRange` beyond the images; lag 0 ignored (warning); maps coarse-grained twice (pixel size, frame centers, `Compute()`); errors of `Compute()` of coarse-grained maps |
| `test_corrmodels.py` | `CorrModels` | models for parabolic/affine profiles and stretched exponentials (limits, value 1 and symmetry at zero displacement, d0 and baseline, q-scaling; Fresnel form of `g2m1_parab()` equal to the former erf form); `CorrModel`: analytic derivatives against finite differences, inversion round trips (any shape, NaNs, values beyond the monotonic part); `validate_params()`; `strexp_mean_time()`; multilag displacements, their sparse operator and the correlations they predict (also with non-uniform times, NaN rates and invalid delays); linear fits of displacements (each method, against `linregress`/`lstsq`, NaNs, too few points, no data); nonlinear fits of correlations (rate and offset, free parameters with bounds, rate and exponent with noise, not enough data; bounded fits are constrained minima of `scipy.optimize.least_squares`; fits that do not converge are reported); lag masks (vectorized, `mask_opening`, `symm_only` with more negative than positive delays); correlations arranged with signed delays; `rate_timetrace()`: same results as a per-time reference implementation (displacements and `fit_corr`), constant rate for every model, `[lag, time]` and signed inputs, non-uniform image times, `[pixel, lag, time]` input, 'free' parameters, joint fits of 'pixel' and 'global' parameters against `scipy.optimize.least_squares` (also with the sample at rest, and an initial d0 below the data); the artificial correlation at zero delay (estimated d0, not fitted with 'free' d0, no effect on the delays selected, not counted in the degrees of freedom of the errors); regularized fits of all times at once: exact data, smoothing increases with the regularization, fast rate changes recovered better than by the quasi-stationary analysis, flows with q, initial guess and range of correlations |
| `test_ratemaps.py` | `RateMaps` | rate maps recover a known velocity field from model correlation maps; outputs (rates, offsets, errors, rss [time, row, column]) and `RateMapsConfig.ini`; displacements and gradients; correlation maps every 2 images, lags that are not multiples of the image step (one-sided fits, warning), correlations with earlier times read once and shifted in memory; `fit_corr`, stretched/compressed exponentials, `fit_yrange` (empty range gives NaN); pixels too fast for the first lag give NaN; invalid options raise `ValueError` (and do not close the correlation maps); `LoadFromConfig()`; `ComputeMultiproc()` gives the files of `Compute()`; parameters with modes 'pixel', 'global' and 'free' (maps, errors, values in the configuration file); maps without lag 0 (d0); gradients of maps coarse-grained with `bin_y != bin_x`, and of one frame; `t_range` (tuple, beyond the last frame, empty); `ProcessPixels()` beyond the maps |
| `test_models.py` | `SALS`, `PostProcFunctions` | r -> q conversion (small-angle limit, Snell); `NearestReplace()`; polar profiles: `ProbeLocation2D`, `radialAverage` and `FindAzimuthalExtrema` on images with a known angular structure; pixel coordinates (pitch 1, center); radial and azimuthal profiles with NaNs, per-bin standard deviation, nbins values |
| `test_ratiomaps.py` | `RatioMaps` | separable float32 smoothing equal to the 3D convolution of `NonAffMaps` (and its Gauss kernel axes); kernel validation; recovers a known mean square displacement (prefactor 3) for all common lags; `log=False` and no `q_values`; `norm_range`; flip and shift of the second set of maps; same result as `NonAffMaps` (with prefactor 3) for a general affine transformation, applied frame by frame; NaN values stay local; chunks of frames give the same result; `t_range` and `crop_roi` only restrict where the ratio is computed; `LoadFromConfig()` and the default configuration file of `dsh-corrmaps`; regressions of `NonAffMaps`; input errors; `Compute()` closes the files it opened, and only those |
| `test_dlsfuncs.py` | `DLSfuncs` | averaging of ALV correlator files: a file with the wrong number of points is skipped with a warning; known decay time and q; `DLSfuncs` computes, it does not plot; `read_file()` reads every row once (blank line and header of the count rates, end of the file) |
| `test_plotter.py` | `Plotter` | style presets (`'origin'`, `'matlab'`, `'matplotlib'`) and their values; the style is applied to each figure and kept when it is drawn later; style methods change only their `Plotter`, and their errors; `Context()`; `save_path`; every plotting method draws the expected artists; only `Plotter` imports matplotlib; `GetStyle()` returns copies; no figure left open after an error; layout keywords of `Figure()`; masked images, automatic aspect and colorbars, common color scale without NaN and inf; `Curves()` keeps the scale of given axes and takes the aliases of Line2D properties; labels and values of `RatioMap()`; masks of `RateFit()` with non-uniform times; coordinate columns of `Iavg.dat` |
| `test_package.py` | all | importing every module prints and logs nothing, also without the optional packages, and leaves the root logger unconfigured; log records come from module loggers (`DSH.<module>`); functions needing a missing optional package raise `ImportError` saying what to install; `ImageConvolve` falls back to scipy without astropy; the version and its release date agree in `DSH.__version__`, `CITATION.cff` and `CHANGELOG.md` |
| `test_roiproc.py` | `ROIproc`, `SALS` | mask generation; ROI averages (from the sparse weights, equal to `ROIAverage()`, also for overlapping, empty and NaN-containing ROIs; 8-bit images); `doDLS()` correlations equal to numpy, with all or a subset of reference times; `AverageG2M1_multi()` on all files; drift detection recovers a known speckle translation (also with the `overlap` sub-pixel method); sub-pixel peak finder; SALS DLS on annuli: g2-1 of partially decorrelated speckle, exported configuration; DLS run from a hand-written configuration file (relative paths and output folder); SLS with dark and optical backgrounds on synthetic images (corrected intensity = sample scattering, repeated runs identical, stored backgrounds unchanged, optical background without photodiode data); exposure time correction factor; best exposure times (the longest one below `MaxSafeAvgIntensity`); ROI labels: `ROIEval` gives one result per ROI (NaN if empty), more than 127 ROIs, SALS ROIs from a raw integer mask; optical background with one photodiode channel and `verbose=2`; decay rates of cI files (`ComputeRates()`): slowly varying rates (output file and columns, `corr_rms` equal to the noise), fitted parameters of the model, non-uniform image times, regularized fit of a fast change, every other reference time (`ref_step`), uneven reference times rejected, end to end from `doDLS()` on decorrelating speckle fields; DLS with 2 exposure times (subset of reference times, drift correction, time delays of the averaged g2-1); negative lags (d0 once); `LoadIavg()` round trip with 1 and 2 ROIs; headers of `Iavg.dat` and `ROIcoords.dat`; configuration round trips of 300 ROIs and with `skiprows`; options and labels of SLS runs from a configuration file; SALS: raw masks of ROIs and pixel masks through the configuration, relative paths of a hand-written configuration, sectors across the negative x axis, `SALSconfig.ini` of runs from a configuration file |
| `test_utils.py` | `SharedFunctions`, `Config` | string parsing, range validation, angle wrapping, file search, ini import/export (also of NumPy scalars and arrays nested in lists, tuples and dicts); analysis log (`LogAnalysisStep()`: started, note, completed and failed lines); the analysis log is written on a best-effort basis (warning if it cannot be written), in the current folder with `folder=''`, one line per entry |
| `test_cli.py` | `serial_corrmap_calc`, `serial_SALSanalysis` | `main()` entry points exist; importing the SALS script has no side effects; missing config returns exit code 1 and leaves the root logger as it was; `dsh-corrmaps` writes one log file per output folder (also in ratio-only runs) and computes correlation maps with the kernel of the configuration file; `dsh-sals` runs an SLS analysis from a configuration file without image and exposure times or without a pixel mask (ROI averages checked); the default config files are installed with the package; `dsh-corrmaps` computes rate maps, displacements and gradients with 1 and 2 processes, and ratio maps; `-skip_rmap` (and its deprecated alias `-skip_vmap`) skips the rate maps |

`conftest.py` holds the shared fixtures: `make_speckle()` (fully developed speckle via a
low-pass filtered complex Gaussian field), `write_mifile` (array -> MIfile in a temp
folder) and a seeded random generator, so results are reproducible.

## Overflow warnings

MIfiles return pixels in their native type (uint8 for 8-bit images), and the package
raises `DSH.SharedFunctions.IntegerOverflowWarning` where integer overflow is possible.
`pytest.ini` hides the expected "native type" warning raised when fixtures open 8-bit
files; the warnings themselves are checked with `pytest.warns` in `test_mifile.py`.

## Known bugs (`xfail`)

Use `@pytest.mark.xfail(strict=True, reason=...)` to document a bug that is found but not
yet fixed (there are none at the moment; the four bugs found when the suite was written
are fixed and their tests, marked "Regression", now pass). They are reported as `XFAIL`, not as failures. Once a bug is fixed the test
starts passing, and `strict=True` turns that into a failure, reminding you to remove
the marker.

## Adding a test

Write a function whose name starts with `test_` in a file `tests/test_*.py`, and use
plain `assert` or `numpy.testing`. Prefer synthetic inputs with a known answer (e.g. a
speckle pattern shifted by a known amount) over real data.
