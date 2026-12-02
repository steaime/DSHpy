# DSHpy
[![tests](https://github.com/steaime/DSHpy/actions/workflows/tests.yml/badge.svg)](https://github.com/steaime/DSHpy/actions/workflows/tests.yml)

 DSHpy is a python package developed to analyze Dynamic Speckle Holography (DSH) videos, as illustrated in: S. Aime, M. Sabato, L. Xiao, and D. A. Weitz, *Dynamic Speckle Holography*, [Phys. Rev. Lett. **127**, 088003 (2021)](https://doi.org/10.1103/PhysRevLett.127.088003).

 The package takes videos of speckle patterns in the form of Multi-Image files (MIfiles) and computes correlation functions resolved in space and time.
 In addition, it uses the correlation values to compute displacements and velocity maps.
 It also processes small angle light scattering (SALS) and dynamic light scattering (DLS) data.

## Installation
 DSHpy requires Python 3.9 or newer. From a clone of this repository (`-e` installs it in editable mode, so that changes to the code are picked up without reinstalling):
```
python -m pip install -e .
```
 Some features need optional packages, installed with `pip install -e ".[<extra>]"`:

| Extra | Packages | Needed for |
|---|---|---|
| `mcmc` | emcee, pandas | `DecayRates.mc_sample_rates()`, `RateMaps.MCsamplePixel()`, `RateMaps.RefineMC()` |
| `postproc` | astropy, scikit-image | `PostProcFunctions`: astropy convolution, `DownsampleImage()` |
| `dls` | cvxpy | `DLSfuncs`: CONTIN-like inversion |
| `all` | all of the above | |
| `test` | pytest | running the test suite (see `tests/README.md`) |

 Installing the package also installs two commands: `dsh-corrmaps` (batch correlation and rate maps, e.g. velocity maps, see `DSH/config/serial_corrmap_config.ini`) and `dsh-sals` (batch SALS analysis, see `DSH/config/SALS_config.ini`).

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
rate_maps = RM.RateMaps(corr_maps, z_profile='Parabolic', q_value=4.25)
vmaps = rate_maps.Compute()
# vmaps: array [time, pixel], pixels in row-major order

# By default, correlations are inverted into displacements, and velocities are the slopes of
# linear fits of displacements vs time delay. With fit_corr=True, correlations are fitted
# directly with the model (nonlinear least squares); fit_yrange=[min, max] restricts the fits
# to a range of displacements (fit_corr=False) or correlations (fit_corr=True)
vmaps = rate_maps.Compute(method='linfit', fit_corr=True, fit_yrange=[None, 0.95])

# Relaxation rates of stretched (beta<1) or compressed (beta>1) exponential decays
# exp(-(rate*tau)^beta), in 1/s (q_value=1)
relax_maps = RM.RateMaps(corr_maps, z_profile='StrExp', beta=1.5).Compute()
# The same, split among 4 processes (in a script: under  if __name__ == '__main__':)
relax_maps = RM.RateMaps(corr_maps, z_profile='StrExp', beta=1.5).ComputeMultiproc(4)
```

 The functions that analyze one time-resolved correlation, e.g. of a region of interest or of a DLS measurement, are in `DecayRates` (`ROIproc.ComputeRates()` applies them to the cI files of `ROIproc.doDLS()`):
```python
from DSH import DecayRates as DR

# corr: correlations c(t, t+tau) as an array [lag, time], for delays of lags images (one per row)
# Relaxation rate as a function of time, fitted time by time (quasi-stationary dynamics)
rate = DR.rate_timetrace(corr, lags, dt=1/fps, z_profile='StrExp', beta=1.0)
# The same, fitted at all times at once (regularized least squares): also for fast changes
rate = DR.fit_rate_regularized(corr, lags, dt=1/fps, z_profile='StrExp', beta=1.0, reg_param=1e-2)
```

## Modules
| Module | Purpose |
|---|---|
| `MIfile`, `MIstack` | Read and write MIfiles; handle several MIfiles as one stack; export and coarse-grain them |
| `ImgFilters` | Remove smooth intensity envelopes (e.g. slowly evolving fringes) from speckle images |
| `Kernel` | Spatial weights used to compute correlation maps |
| `CorrMaps` | Intensity correlation maps, resolved in space and time |
| `DecayRates` | Decay rates from one correlation function, or from one time-resolved correlation (a pixel, a region of interest, a DLS measurement): models (flow profiles, stretched or compressed exponentials), inversion into displacements, fits of a constant rate, rate as a function of time (time by time, or all times at once by regularized least squares), Monte-Carlo sampling |
| `RateMaps` | Rate maps from correlation maps, applying `DecayRates` to every pixel: velocities (parabolic or affine flow profiles) or relaxation rates (stretched or compressed exponential decays), from displacements or by fitting the correlations. Called `VelMaps` up to version 1.1 |
| `NonAffMaps` | Maps of out-of-plane mean square displacements, from correlation maps of light scattered at small and large angles |
| `CorrDecay` | Maps of relaxation times: stretched-exponential fits of coarse-grained correlation maps |
| `ROIproc` | Averages and time correlations on regions of interest (ROIs): static and dynamic light scattering, drift correction, decay rates as a function of time |
| `SALS` | Small angle light scattering |
| `DLSfuncs` | Correlation functions from ALV correlators: averages, CONTIN-like inversion |
| `PostProcFunctions` | Post-processing of images and maps: radial and azimuthal averages, profiles, convolutions with NaNs |
| `IOfunctions`, `Config`, `SharedFunctions` | Input/output of results, `.ini` configuration files, utilities |

## Tutorials
 The Jupyter notebooks in the `tutorials` folder illustrate how to use the package. They read their input data in `tutorials/data` (see [tutorials/data/README.md](tutorials/data/README.md)) and write their results in `tutorials/output`:

| Notebook | Content | Data |
|---|---|---|
| `tutorial1_mifiles.ipynb` | MIfiles and MIstacks; removal of intensity envelopes | `data/samples`, synthetic images |
| `tutorial2_corrmaps.ipynb` | Kernels and correlation maps | `data/samples` |
| `tutorial3_ratemaps.ipynb` | Decay rates from correlations: constant rate (flows, stretched and compressed exponentials), rate varying in time (quasi-stationary analysis, regularized fit), rate maps; Monte-Carlo refinement (under development) | synthetic correlations, generated in the notebook |
| `tutorial4_ROIs.ipynb` | Processing regions of interest | `data/ROI_test` |
| `tutorial5_SALS.ipynb` | Small angle light scattering | `data/SALS_test`: DLS part only, SLS images not available yet; synthetic images for background correction |
| `tutorial6_DriftCorrection.ipynb` | Speckle translations and drift correction (run tutorial 4 first) | `data/ROI_test` |
| `tutorial7_DLSanalysis.ipynb` | DLS data from a commercial ALV goniometer | not available yet |

 Tutorials 1 to 4 and 6 can be run as they are, and so can the DLS part of tutorial 5. The SLS part of tutorial 5 and tutorial 7 need experimental data that are not distributed with DSHpy yet (a note at the top of each says which files): for now, they show the results obtained on the original data.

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
 and mention the version of DSHpy that you used (`DSH.__version__`). The citation is also in [CITATION.cff](CITATION.cff), from which GitHub generates the "Cite this repository" entry of this page.

## Development
 Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md). To run the tests, install the package with `pip install -e ".[test]"` and run `python -m pytest` (see [tests/README.md](tests/README.md)); GitHub Actions runs them on Linux, Windows and macOS for every pull request. Bugs and questions: [GitHub issues](https://github.com/steaime/DSHpy/issues).

## License
 DSHpy is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (SPDX: `GPL-3.0-or-later`). See [LICENSE](LICENSE) for the full text.
