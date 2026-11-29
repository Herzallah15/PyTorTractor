# PyTorTractor

PyTorTractor computes hadronic correlation functions for lattice QCD in the
distillation (LapH) framework. The tensor algebra runs on PyTorch (CPU, CUDA or Apple
MPS).

The code covers the full chain from operators to numbers:

1. **Wick contractions.** Hadron operators are written symbolically, e.g.
   `twoHO(rep=(1/2, 1), I=1/2, I3=1/2, A=Kaon, B=Pion)`. All Wick diagrams of a
   correlator are generated, including Grassmann signs and the simplifications from
   baryon symmetries, and stored in HDF5.
2. **Clustering.** Every diagram is split into its connected pieces, and identical
   pieces of different diagrams are merged. Each distinct tensor contraction is
   evaluated only once.
3. **Evaluation.** Hadron operators get their spin and displacement structure from
   operator-information files. Each cluster is contracted with perambulators and mode
   doublets/triplets as one batched `einsum` with a cached contraction path.
   Sparse-grid perambulators are supported for current insertions.

## Repository layout

```
pytortractor/          the package
├── wick/              symbolic operators, Wick contraction, diagram I/O and plotting
├── clustering/        diagrams -> connected, de-duplicated tensor contractions
├── operators/         hadron operators with explicit spin/displacement structure
├── loaders/           HDF5 -> torch: perambulators, mode doublets/triplets, device choice
├── contraction/       numerical evaluation of correlators
├── indices.py         einsum index conventions
└── legacy.py          flat namespace used by version_1 scripts
Source/                entry points with the version_1 module names
UnitTests/             regression tests against reference values
Main/                  example notebook
CT.py                  example batch job (correlation matrix on a cluster)
version_1/             previous version of the code
```

### Package modules

| module | content |
|---|---|
| `wick.hadrons` | quark-level operator algebra (`hdrn`, `h2`, `mh2`, ..., `bar`) |
| `wick.states` | flavor structure of common hadrons, isospin projection (`twoHO`) |
| `wick.contraction` | operators on time slices (`OpTimeSlice`) and their contraction |
| `wick.io` | HDF5 output of diagrams (`writeresults`), merging of diagram files |
| `clustering.topology` | connected pieces of diagrams and their de-duplication |
| `operators.hadron` | single-hadron operators (`Hadron`) |
| `operators.multi_hadron` | two- and three-hadron operators (`TwoHadron`, `ThreeHadron`) |
| `operators.strings` | operators from correlator strings (`Hadrons_from_Strings`) |
| `loaders.perambulators` | perambulators and sparse-grid perambulators |
| `loaders.modes` | mode doublets and (compressed) mode triplets |
| `contraction.correlator` | `PyCorrTorch`: correlator of general operators |
| `contraction.single` | `PyCorrTorch_SingleCor`: one product of single-hadron operators |
| `contraction.plan` | time-independent plan of the tensors of a cluster |
| `contraction.paths`, `contraction.cache` | cached contraction paths and prepared correlators |

## Installation

```bash
pip install -e .            # numpy, torch, h5py, opt_einsum
pip install -e ".[plot]"    # additionally matplotlib, for drawing diagrams
```

## Usage

Generating the Wick diagrams of a correlator:

```python
from pytortractor import OpTimeSlice, Pion, bar, writeresults

sink, source = OpTimeSlice(1, Pion(1)), OpTimeSlice(0, bar(Pion(1)))
diagrams = (sink * source).Laudtracto()
writeresults(diagrams, sink, source, path="WickDiagrams/pion_pion.hdf5")
```

Evaluating it:

```python
from pytortractor import (Hadrons_from_Strings, PyCorrTorch, PyTor_MDoublet,
                          PyTor_Perambulator, get_best_device)

device = get_best_device(use_gpu=True, cplx128=True)
perambulators = {"Light": PyTor_Perambulator(Path_Perambulator="perambs_ud.hdf5", Device=device),
                 "Strange": None, "Charm": None}
mode_doublets = PyTor_MDoublet(Path_ModeDoublet="mode_doublets.hdf5", Device=device)

corr = "<Corr>{pion P=[0,0,0] A1um_1 SS_0} {pion P=[0,0,0] A1um_1 SS_0}</Corr>"
info = Hadrons_from_Strings(string=corr, strangeness=0)
hadrons = info.get_Hadrons()

C = [PyCorrTorch(SinkTime=t, SourceTime=0, Hadrons=hadrons,
                 Path_Wicktract="WickDiagrams/pion_pion.hdf5")
     .TorchTractor(All_Perambulators=perambulators, ModeDoublets=mode_doublets)
     for t in range(8)]
```

## Performance

A correlator is usually evaluated for many (sink, source) time pairs. Everything that
does not depend on the time slices is computed once and reused:

| work | version_1 | current version |
|---|---|---|
| reading and clustering the Wick diagrams | every time pair | once per diagram file |
| spin-structure expansion of the operators, explicit perambulators | every time pair | once per (diagram file, operators) |
| einsum indices, Dirac components and coefficients of every tensor | every time pair | once per cluster |
| contraction-path search for large contractions | every time pair | once per pattern |
| reading two-/three-hadron operator tables | every operator construction | once per file and operator |
| decompressing mode triplets | Python loop over all elements | vectorised indexing |

Cached objects are identified by content (file path, modification time and size, and
all operator parameters), so modified input files are read again. The caches can be
inspected and controlled:

```python
import pytortractor as ptt

ptt.cache_info()                 # entries, hits and misses
ptt.set_cache_size(setups=4096)  # number of prepared correlators kept in memory
ptt.clear_caches()
ptt.set_cache_enabled(False)     # recompute everything for every time pair
```

## Version 1

`version_1/` contains the previous implementation, a flat directory of modules
(`Source/`) used through star-imports. Scripts written for it run unchanged with the
current version: `sys.path.append(".../Source")` followed by `from PyTorTractor import *`,
or `%run ../Source/PyTorTractor.py` in a notebook, provides the same names. Compared
with version_1, duplicated and unused code was removed, the modules were organised into
the `pytortractor` package and the time-independent work is cached as described above.

## Tests

The regression tests compare correlators with reference values. They need the input
data (perambulators, modes, operator-information files and Wick-diagram files) in
`Data/`, `Hadron_Info/` and `WickDiagrams/`, which are not part of the repository
because of their size.

```bash
cd UnitTests
python WD_Unit_Tests.py   # writes the Wick-diagram files used by the tests
python Unit_Tests.py      # numerical regression tests
```
