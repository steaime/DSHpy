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
- the build of the sdist and wheel, checked with `twine check --strict`.

CI installs the package without `-e` and runs `pytest` (not `python -m pytest`, which
would import `DSH` from the repository folder), so the tests run on the package as users
install it. To run the linter locally: `python -m pip install ruff`, then `ruff check`.

## What is covered

| File | Module(s) | What is checked |
|---|---|---|
| `test_mifile.py` | `MIfile` | write/read round-trip for 8/16-bit, float, double; crop ROI and z-range; negative image indexes; time traces of single pixels; header and gap bytes; export; merge; coarse-graining (with NaNs) against a numpy reference |
| `test_mistack.py` | `MIstack` | `CoarseGrain()` on a stack whose pixel values encode lag and image index: lags in numeric order (whatever the order the MIfiles were loaded in) and time bins in time order, with 1 or 4 threads (the first chunk of time bins made to finish last), with and without `merge`, with binning along time and lags and a `zRange` with step; `stack_shape` and `idx_list` of the merged file; stacks loaded from one merged MIfile (written by `Export()` or `CoarseGrain()` with `merge=True`, from a filename, a `pathlib.Path` or an MIfile object): MIfiles, lag indexes, images, pixel values and time traces as the original stack, header and gap bytes, no `idx_list` (warning), inconsistent metadata rejected, files exported from them do not inherit `stack_shape`, a file without `stack_shape` is a stack of one MIfile; `GetMIfile()` of the first MIfile and out of range; `GetTimetrace()` on a stack of one MIfile |
| `test_imgfilters.py` | `ImgFilters` | envelope estimation (masked normalized convolution, Gaussian attenuation of a sinusoid, dark offset); envelope removal flattens images and leaves masked pixels untouched; `full`/`fluct` modes; drifting fringes on frozen speckles: spurious decay of the ROI correlation removed; sliding-window averaging of envelopes on images i-N...i+N (constant and Gaussian weights, truncation at the stack ends); averaging-window calibration (frozen vs independent speckles, noise variance vs measured structure function, Gaussian weights for drifting envelopes); diagnostics (speckle size, multiplicative vs additive modulation); MIfile round trip (uint8 output, clipping, coarse-grained envelope file, metadata) |
| `test_kernel_corrmaps.py` | `Kernel`, `CorrMaps`, `RateMaps` | kernel normalization/symmetry; convolution edge normalization; correlation maps on synthetic speckle: identical frames give 1, independent speckles give ~0, intensity rescaling is irrelevant, contrast d0 ~ 1; reload from `CorrMapsConfig.ini`; time trace of a single pixel; velocity maps (whole maps and single pixels) recover a known velocity field from model correlation maps; displacements and gradients computed from them; rate maps: correlation maps computed every 2 images, fits of correlations (`fit_corr`) with all methods, stretched/compressed exponential decays (both with and without `fit_corr`), `fit_yrange` (points used are in range; no points give NaN), pixels too fast for the first lag give NaN, invalid options raise `ValueError`, options exported to and read from the configuration file; output names (`_rateMap*`, `RateMapsConfig.ini`) and folders written by `VelMaps` still read; `ComputeMultiproc()` gives the same files as `Compute()` (several processes, chunks, assembled at once or later); `GetCorrValues()` not flipped by default, flipped values with correlation maps every 2 images; `LoadFromConfig()` on `RateMapsConfig.ini` and on older files; coarse-grained correlation maps (`MIstack.CoarseGrain()`, merged or not): the merged file read with `MIstack(merged_fname, Load=True)` gives the same maps as separate files, without warnings, `CorrMaps.LoadCoarseGrained()` + `RateMaps` give back the bin-averaged velocities with the right time step (image step from the source `CorrMapsConfig.ini`, from `corrmaps_config`/`img_step`, or 1 with a warning), `ComputeMultiproc()` and `LoadFromConfig()` on them, `outFolder` holding other correlation maps refused; rate maps without lag 0 (d0) |
| `test_decayrates.py` | `DecayRates`, `RateMaps` | names moved from `RateMaps` are still exposed by it; g2-1 models for parabolic/affine profiles and stretched exponentials (limits, value 1 and symmetry at zero displacement, d0 and baseline, q-scaling); LUT and analytic inversion round-trips (any shape, NaNs, values out of range), `invert_corr()` with q, d0 and baseline; model and inverter of each `z_profile`; nonlinear fits of correlations (rate and offset, not enough data); joint fit of rate and stretching exponent (exact and noisy data, q, d0, baseline, bounds on the exponent); linear fits of displacements (each method, NaNs, too few points); multilag displacements, their sparse operator and the correlations they predict (also with non-uniform times); correlations arranged with signed delays; time-resolved rates (quasi-stationary): constant rate for every model, with and without `fit_corr`, slowly varying rate, `[lag, time]` and signed inputs give the same result, non-uniform image times, same result as `RateMaps.ProcessSinglePixel()`; regularized fits of all times at once: exact data, smoothing increases with the regularization, fast rate changes recovered better than by the quasi-stationary analysis, flows with q, initial guess and range of correlations; Monte-Carlo: uncertainties, posterior maximal near the true rate, starting positions of the walkers (spread also for zero prior averages), sampling (skipped without emcee) |
| `test_models.py` | `SALS`, `CorrDecay`, `PostProcFunctions` | r -> q conversion (small-angle limit, Snell); stretched-exponential fits recover known relaxation times, exponents and baselines (and are still reachable from `PostProcFunctions`); polar profiles: `ProbeLocation2D`, `radialAverage` and `FindAzimuthalExtrema` on images with a known angular structure; pixel coordinates (pitch 1, center); radial and azimuthal profiles with NaNs, per-bin standard deviation, nbins values; `NonAffMaps` Gaussian kernel axes |
| `test_dlsfuncs.py` | `DLSfuncs` | averaging of ALV correlator files: a file with the wrong number of points is skipped with a warning; known decay time and q |
| `test_package.py` | all | importing every module prints and logs nothing, also without the optional packages, and leaves the root logger unconfigured; log records come from module loggers (`DSH.<module>`); functions needing a missing optional package raise `ImportError` saying what to install; `ImageConvolve` falls back to scipy without astropy |
| `test_roiproc.py` | `ROIproc`, `SALS` | mask generation; ROI averages; drift detection recovers a known speckle translation (also with the `overlap` sub-pixel method); sub-pixel peak finder; SALS DLS on annuli: g2-1 of partially decorrelated speckle, exported configuration; DLS run from a hand-written configuration file (relative paths and output folder); SLS with dark and optical backgrounds on synthetic images (corrected intensity = sample scattering, repeated runs identical, stored backgrounds unchanged, optical background without photodiode data); exposure time correction factor; ROI labels: `ROIEval` gives one result per ROI (NaN if empty), more than 127 ROIs, SALS ROIs from a raw integer mask; optical background with one photodiode channel and `verbose=2`; decay rates of cI files (`ComputeRates()`): slowly varying rates for each model (output file and columns, `corr_rms` equal to the noise), non-uniform image times, regularized fit of a fast change, every other reference time (`ref_step`), uneven reference times rejected, end to end from `doDLS()` on decorrelating speckle fields |
| `test_utils.py` | `SharedFunctions`, `Config` | string parsing, range validation, angle wrapping, file search, ini import/export (also of NumPy scalars and arrays nested in lists, tuples and dicts) |
| `test_cli.py` | `serial_corrmap_calc`, `serial_SALSanalysis` | `main()` entry points exist; importing the SALS script has no side effects; missing config returns exit code 1 and leaves the root logger as it was; `dsh-corrmaps` writes one log file per output folder (also in non-affine-only runs) and computes correlation maps with the kernel of the configuration file; `dsh-sals` runs an SLS analysis from a configuration file without image and exposure times or without a pixel mask (ROI averages checked); the default config files are installed with the package; `dsh-corrmaps` computes rate maps, displacements and gradients with 1 and 2 processes |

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
