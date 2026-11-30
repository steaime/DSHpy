# DSHpy
[![tests](https://github.com/steaime/DSHpy/actions/workflows/tests.yml/badge.svg)](https://github.com/steaime/DSHpy/actions/workflows/tests.yml)

 DSHpy is a python package developed to analyze Dynamic Speckle Holography (DSH) videos as illustrated in: S. Aime, M. Sabato, L. Xiao, and D. Weitz, *Dynamic Speckle Holography*, Phys. Rev. Lett. (2021).
 
 The package takes videos of speckle patterns in the form of Multi-Image files (MIfiles) and computes correlation functions resolved in space and time. 
 In addition, it uses the correlation values to compute displacements and velocity maps.
 
## Installation
 DSHpy requires Python 3.9 or newer. From a clone of this repository (`-e` installs it in editable mode, so that changes to the code are picked up without reinstalling):
```
python -m pip install -e .
```
 Some features need optional packages, installed with `pip install -e ".[<extra>]"`:

| Extra | Packages | Needed for |
|---|---|---|
| `mcmc` | emcee, pandas | `VelMaps.MCsamplePixel()`, `VelMaps.RefineMC()` |
| `postproc` | astropy, scikit-image | `PostProcFunctions`: astropy convolution, `DownsampleImage()` |
| `dls` | cvxpy | `DLSfuncs`: CONTIN-like inversion |
| `all` | all of the above | |
| `test` | pytest | running the test suite (see `tests/README.md`) |

 Installing the package also installs two commands: `dsh-corrmaps` (batch correlation and velocity maps, see `DSH/config/serial_corrmap_config.ini`) and `dsh-sals` (batch SALS analysis, see `DSH/config/SALS_config.ini`).

## Usage
 The package comes with tutorials that illustrate how to: (1) work with MIfiles; (2) compute correlation maps; (3) convert the correlation maps into displacements and velocity maps.

 In addition, the package includes one module (SALS) to process small angle light scattering data. One tutorial is dedicated to SALS analysis using this python package.

 DSHpy reports progress and problems through Python's `logging` module, with one logger per module (`DSH.CorrMaps`, `DSH.VelMaps`, ...). Warnings are printed by default; to also see the progress messages, in a script or notebook:
```python
import logging
logging.basicConfig(level=logging.INFO)          # all messages from INFO up
logging.getLogger('DSH').setLevel(logging.DEBUG) # more details from DSHpy only
```


## License
 DSHpy is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (SPDX: `GPL-3.0-or-later`). See [LICENSE](LICENSE) for the full text.
