# DSHpy
[![tests](https://github.com/steaime/DSHpy/actions/workflows/tests.yml/badge.svg)](https://github.com/steaime/DSHpy/actions/workflows/tests.yml)
[![docs](https://readthedocs.org/projects/dshpy/badge/?version=latest)](https://dshpy.readthedocs.io)
[![PyPI](https://img.shields.io/pypi/v/dshpy)](https://pypi.org/project/dshpy/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25191795.svg)](https://doi.org/10.5281/zenodo.25191795)

 DSHpy is a python package developed to analyze Dynamic Speckle Holography (DSH) videos, as illustrated in: S. Aime, M. Sabato, L. Xiao, and D. A. Weitz, *Dynamic Speckle Holography*, [Phys. Rev. Lett. **127**, 088003 (2021)](https://doi.org/10.1103/PhysRevLett.127.088003).

 The package takes videos of speckle patterns in the form of Multi-Image files (MIfiles) and computes correlation functions resolved in space and time.
 In addition, it uses the correlation values to compute maps of decay rates (velocities of flows, relaxation rates) and of out-of-plane displacements.
 It also processes small angle light scattering (SALS) and dynamic light scattering (DLS) data.

 Documentation, with the API reference and the tutorials: [dshpy.readthedocs.io](https://dshpy.readthedocs.io).

## Installation
 DSHpy requires Python 3.9 or newer. From version 1.2.1 on, it is published on PyPI as `dshpy` (the package is still imported as `DSH`):
```
python -m pip install dshpy
```
 To work on the code, install it from a clone of this repository instead (`-e` installs it in editable mode, so that changes to the code are picked up without reinstalling):
```
python -m pip install -e .
```
 Some features need optional packages, installed with `pip install "dshpy[<extra>]"` (or `pip install -e ".[<extra>]"` from a clone):

| Extra | Packages | Needed for |
|---|---|---|
| `postproc` | astropy, scikit-image | `PostProcFunctions`: astropy convolution, `DownsampleImage()` |
| `dls` | cvxpy | `DLSfuncs`: CONTIN-like inversion |
| `all` | all of the above | |
| `test` | pytest | running the test suite (see `tests/README.md`) |
| `docs` | sphinx, myst-nb, furo | building the documentation (`docs`) |

 Installing the package also installs two commands: `dsh-corrmaps` (batch correlation, rate and ratio maps, see `DSH/config/serial_corrmap_config.ini`) and `dsh-sals` (batch SALS analysis, see `DSH/config/SALS_config.ini`).

## Quick start
 From a video of speckle patterns, saved as an MIfile (a raw binary file with the images one after the other) and its metadata (an `.ini` file with the number and shape of the images, the pixel format, the frame rate, ...: see `tutorials/data/samples/metadata.ini` for an example):
```python
from DSH import MIfile as MI
from DSH import Kernel
from DSH import CorrMaps as CM
from DSH import RateMaps as RM

mi_file = MI.MIfile('images.dat', 'metadata.ini')

# Spatial weights of the correlations: Gaussian kernel, 11x11 pixels, sigma = 2.5 pixels
kernel = Kernel.Kernel()
kernel.Initialize(shape=11, kernel_type='Gauss', params={'sigma': 2.5}, padding=True)

# Correlation maps for delays of 1, 2, 4 and 8 images, saved in the folder 'analysis'
corr_maps = CM.CorrMaps(mi_file, 'analysis', [1, 2, 4, 8], kernel)
cmaps = corr_maps.Compute(return_maps=True)
# cmaps[0]: contrast (d0); cmaps[i]: correlations for the i-th delay, normalized by d0.
# Each is an array [time, row, column]

# Velocity maps from the correlation maps, saved in the same folder (_rateMap.dat).
# q_value: scattering vector projected on the image plane. With q in 1/um and the frame
# rate (fps in metadata.ini) in images per second, velocities are in um/s
rate_maps = RM.RateMaps(corr_maps, corr_model='parabolic', q_value=4.25)
vmaps = rate_maps.Compute(return_maps=True)
# vmaps: array [time, row, column]. Errors, offsets and residuals are saved as well:
# rate_maps.GetMaps('rate_err') returns them as an MIfile

# By default, correlations are inverted into displacements, and velocities are the slopes of
# linear fits of displacements vs time delay. With fit_corr=True, correlations are fitted
# directly with the model (nonlinear least squares); fit_yrange=[min, max] restricts the fits
# to a range of displacements (fit_corr=False) or correlations (fit_corr=True)
rate_maps = RM.RateMaps(corr_maps, corr_model='parabolic', q_value=4.25, method='linfit',
                        fit_corr=True, fit_yrange=[None, 0.95])

# Relaxation rates of stretched (beta<1) or compressed (beta>1) exponential decays
# exp(-(rate*tau)^beta), in 1/s (q_value=1). Parameters of the model (d0, baseline, beta) are
# fixed (a number), or fitted: 'free' (every pixel and time), 'pixel' (one value per pixel)
# or 'global' (one value for all pixels)
params = {'d0': 0.9, 'beta': {'mode': 'pixel', 'bounds': [0.2, 4.0]}}
rate_maps = RM.RateMaps(corr_maps, corr_model='strexp', params=params)
# Computed by 4 processes (in a script: under  if __name__ == '__main__':)
rate_maps.ComputeMultiproc(4)
beta_map = rate_maps.GetMaps('beta').Read(closeAfter=True)    # [1, row, column]

# Correlation maps averaged on 4x4 pixels (bin_t, bin_tau: frames, lags), saved in another
# folder (the original maps are kept): a new set of correlation maps, analyzed as any other
cg_maps = corr_maps.CoarseGrain('analysis_cg', bin_x=4)
cg_rates = RM.RateMaps(cg_maps, corr_model='strexp', params=params).Compute(return_maps=True)
```

 Every analysis step writes one line when it starts (with its main parameters) and one when it ends (with its run time) in `analysis_log.txt`, in its output folder.

 The functions that analyze one time-resolved correlation, e.g. of a region of interest or of a DLS measurement, are in `CorrModels` (`ROIproc.ComputeRates()` applies them to the cI files of `ROIproc.doDLS()`):
```python
from DSH import CorrModels as CMod

# corr: correlations c(t, t+tau) as an array [lag, time], for delays of lags images (one per row)
# Relaxation rate as a function of time, fitted time by time (quasi-stationary dynamics)
rate = CMod.rate_timetrace(corr, lags, dt=1/fps, corr_model='strexp')
# With the exponent fitted (one value for all times), and all results (errors, delays used, ...)
res = CMod.rate_timetrace(corr, lags, dt=1/fps, corr_model='strexp', params={'beta': {'mode': 'pixel'}},
                        full_output=True)
# Fitted at all times at once (regularized least squares): also for fast changes
rate = CMod.fit_rate_regularized(corr, lags, dt=1/fps, corr_model='strexp', reg_param=1e-2)
```

 All the figures are made by `Plotter`, with the style of Origin (default), Matlab or matplotlib:
```python
from DSH import Plotter

plotter = Plotter.Plotter()                  # or Plotter.Plotter(style='matlab')
fig, ax = plotter.RateMap(rate_maps, frame=10, colorbar_label='rate [1/s]', save_path='rate_map.png')
fig, axes = plotter.RateFit(res, dt=1/fps)   # rate and delays fitted
```

## Modules
| Module | Purpose |
|---|---|
| `MIfile`, `MIstack` | Read and write MIfiles; handle several MIfiles as one stack; export and coarse-grain them |
| `ImgFilters` | Remove smooth intensity envelopes (e.g. slowly evolving fringes) from speckle images |
| `Kernel` | Spatial weights used to compute correlation maps |
| `CorrMaps` | Intensity correlation maps, resolved in space and time; their coarse-graining in space, time and lag |
| `CorrModels` | Decay rates from one correlation function, or from one time-resolved correlation (a pixel, a region of interest, a DLS measurement): models (flow profiles, stretched or compressed exponentials) with fixed or fitted parameters, inversion into displacements, fits of a constant rate, rate as a function of time (time by time, or all times at once by regularized least squares) |
| `RateMaps` | Rate maps from correlation maps, applying `CorrModels` to every pixel: velocities (parabolic or affine flow profiles) or relaxation rates (stretched or compressed exponential decays), from displacements or by fitting the correlations, with maps of the fitted parameters of the model. Called `VelMaps` up to version 1.1 |
| `RatioMaps` | Ratio of two sets of correlation maps, e.g. maps of out-of-plane mean square displacements from correlation maps of light scattered at two angles. Called `NonAffMaps` up to version 1.1 |
| `ROIproc` | Averages and time correlations on regions of interest (ROIs): static and dynamic light scattering, drift correction, decay rates as a function of time |
| `SALS` | Small angle light scattering |
| `DLSfuncs` | Correlation functions from ALV correlators: averages, CONTIN-like inversion |
| `PostProcFunctions` | Post-processing of images and maps: radial and azimuthal averages, profiles, convolutions with NaNs |
| `Plotter` | All the figures: images, correlation maps and timetraces, fits and maps of decay rates, ROIs, light scattering, DLS; style presets (Origin, Matlab, matplotlib) |
| `IOfunctions`, `Config`, `SharedFunctions` | Input/output of results, `.ini` configuration files, utilities |

## Tutorials
 The Jupyter notebooks in the `tutorials` folder illustrate how to use the package. They read their input data in `tutorials/data` (see [tutorials/data/README.md](tutorials/data/README.md)) and write their results in `tutorials/output`. Each ends with a section on the `Plotter` methods for its modules:

| Notebook | Content | Data |
|---|---|---|
| `tutorial1_mifiles.ipynb` | MIfiles and MIstacks; removal of intensity envelopes | `data/samples`, synthetic images |
| `tutorial2_corrmaps.ipynb` | Kernels and correlation maps | `data/samples` |
| `tutorial3_ratemaps.ipynb` | Decay rates from correlations: constant rate (flows, stretched and compressed exponentials), parameters of the models, rate varying in time (quasi-stationary analysis, regularized fit), rate maps (parameter maps, coarse-grained correlation maps) | synthetic correlations, generated in the notebook |
| `tutorial4_ROIs.ipynb` | Processing regions of interest | `data/ROI_test` |
| `tutorial5_SALS.ipynb` | Small angle light scattering | `data/SALS_test`; synthetic images for background correction |
| `tutorial6_DriftCorrection.ipynb` | Speckle translations and drift correction (run tutorial 4 first) | `data/ROI_test` |
| `tutorial7_DLSanalysis.ipynb` | DLS data from a commercial ALV goniometer | `data/DLS` |

 All tutorials can be run as they are.

## Logging
 DSHpy reports progress and problems through Python's `logging` module, with one logger per module (`DSH.CorrMaps`, `DSH.RateMaps`, ...). Warnings are printed by default; to also see the progress messages, in a script or notebook:
```python
import logging
logging.basicConfig(level=logging.INFO)          # all messages from INFO up
logging.getLogger('DSH').setLevel(logging.DEBUG) # more details from DSHpy only
```

## Citing DSHpy
 If you use DSHpy in your research, please cite:

 S. Aime, M. Sabato, L. Xiao, and D. A. Weitz, *Dynamic Speckle Holography*, Phys. Rev. Lett. **127**, 088003 (2021), [doi:10.1103/PhysRevLett.127.088003](https://doi.org/10.1103/PhysRevLett.127.088003)
```bibtex
@article{Aime2021,
  title   = {Dynamic Speckle Holography},
  author  = {Aime, Stefano and Sabato, Matteo and Xiao, Lizhi and Weitz, David A.},
  journal = {Physical Review Letters},
  volume  = {127},
  number  = {8},
  pages   = {088003},
  year    = {2021},
  doi     = {10.1103/PhysRevLett.127.088003}
}
```
 and mention the version of DSHpy that you used (`DSH.__version__`). DSHpy is archived on Zenodo, [doi:10.5281/zenodo.25191795](https://doi.org/10.5281/zenodo.25191795): this DOI covers all versions, and each version has its own DOI, listed on that page. The citation is also in [CITATION.cff](CITATION.cff), from which GitHub generates the "Cite this repository" entry of this page.

## Development
 Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md), planned work in [ROADMAP.md](ROADMAP.md). How to set up the code, run the tests, the tutorials and the linter, and release a version: [CONTRIBUTING.md](CONTRIBUTING.md). GitHub Actions runs the tests on Linux, Windows and macOS, and the tutorials, for every pull request. Bugs and questions: [GitHub issues](https://github.com/steaime/DSHpy/issues).

 Each version is a git tag `v<version>` (`v1.1`, `v1.2`, ...): `pip install git+https://github.com/steaime/DSHpy@v1.2` installs that version, and `git diff v1.1 v1.2` shows what changed.

## License
 DSHpy is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (SPDX: `GPL-3.0-or-later`). See [LICENSE](LICENSE) for the full text.
