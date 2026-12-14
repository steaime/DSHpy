# DSHpy

DSHpy is a python package developed to analyze Dynamic Speckle Holography (DSH) videos, as illustrated in:
S. Aime, M. Sabato, L. Xiao, and D. A. Weitz, *Dynamic Speckle Holography*,
[Phys. Rev. Lett. **127**, 088003 (2021)](https://doi.org/10.1103/PhysRevLett.127.088003).

The package takes videos of speckle patterns in the form of Multi-Image files (MIfiles) and computes correlation
functions resolved in space and time. In addition, it uses the correlation values to compute maps of decay rates
(velocities of flows, relaxation rates) and of out-of-plane displacements. It also processes small angle light
scattering (SALS) and dynamic light scattering (DLS) data.

The source code, the issue tracker and the citation of DSHpy are on
[GitHub](https://github.com/steaime/DSHpy).

## Installation

```{include} ../README.md
:start-after: "## Installation"
:end-before: "## Tutorials"
```

```{toctree}
:hidden:
:maxdepth: 2

tutorials
api
changelog
```
