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
test/                  unit tests on toy data (pytest)
UnitTests/             regression tests against reference values (need the production data)
regression/            additional tests on production data (pytest, run separately)
Main/                  worked examples and test overview on toy data (Main.ipynb)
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
pip install -e ".[test]"    # additionally matplotlib, pytest and sympy, for the tests and Main/Main.ipynb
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

## Testing

### Why

A correlator in this framework combines many conventions: Grassmann signs of the Wick
contraction, the direction and spin order of every perambulator, complex conjugation on
the source time slice, the index order of mode doublets and triplets, momentum phases on
the sparse grid, and the merging of diagrams related by baryon symmetries. A mistake in
any of them still produces numbers of plausible size, so correlators cannot be checked
by looking at them. In addition, the production input (perambulators, modes,
operator-information files) is large and not public, so tests based on it cannot run in
a public repository or on every change.

### How the tests are built

The tests in `test/` need no input files. They generate toy data with fixed random
seeds: perambulators for light and strange quarks, mode doublets and triplets, and
sparse-grid perambulators, with 4 eigenvectors and 4 time slices. The data is written
in the HDF5 layout of the production files and read back with the loaders of the
package. Toy operators are defined by explicit spin structures and coefficients instead
of operator files. Random, unstructured numbers are used on purpose: data with physical
symmetries can hide a transposed index, random data cannot.

Every correlator computed by `PyCorrTorch` is compared with a calculation that does not
use its internals:

| reference | what it checks |
|---|---|
| correlators written out by hand from Wick's theorem (pion, kaon, nucleon, $\pi^+\pi^+$) | the diagram files and the full numerical result for simple cases |
| an independent evaluator (`test/reference.py`) that contracts every Wick diagram as a single `einsum` with explicit spin sums | about 40 correlators with random operators: one and two hadrons, mesons and baryons, disconnected diagrams, three-point functions |
| an unsimplified Wick contraction (`reference.brute_force_diagrams`) that sums over all quark pairings with their permutation signs | the generated diagrams of mesons, and the merging of baryon diagrams, which is exact for operators with the symmetry of real baryon operators |
| exact Clebsch-Gordan coefficients (sympy) | the isospin tables used for two-hadron operators |

Further tests cover the individual parts: HDF5 layouts and loaders, the $\gamma_5$
reconstruction of backward perambulators, compressed mode triplets, naming of momenta
and displacements, operator files and correlator strings, clustering of diagrams, reuse
of prepared correlators across time slices, the out-of-memory fallback, and the entry
points used by scripts written for version_1.

Known problems of the code are recorded in `test/test_known_issues.py` as tests that
describe the correct behaviour and are marked `xfail(strict=True)`. They are reported as
expected failures and turn into errors once a problem is fixed:

- two entries of the isospin table for $\tfrac12 \otimes \tfrac32$ ($I=2$, $I_3=\pm1$) are swapped;
- sparse-grid coordinates are correct only for lattice extent = (grid spacing)$^2$, which affects current insertions with non-zero momentum on other lattices;
- operators whose terms have different displacements in unequal numbers cannot be stacked;
- a correlator without Wick diagrams (e.g. $\langle \pi^0 \bar\eta \rangle$) raises an error instead of returning zero;
- `Use_Triplet_Identity` produces wrong group names for displaced triplets without `dlen`;
- a few methods of the symbolic operator algebra are broken: `h4.__eq__`, the products `mh2 * mhdrn`,
  `mhdrn * h2` and `hdrn * mh3`, and `qrk.ghadron`.

### Running

```bash
pip install -e ".[test]"
python -m pytest test              # about 15 s on a laptop CPU: 499 passed, 11 xfailed
python -m pytest test -k nucleon   # a subset
```

`Main/Main.ipynb` shows a selection of the comparisons together with the Wick diagrams
and runs the full suite at the end. `test/README.md` lists the test modules.

### Regression tests with production data

`UnitTests/` compares correlators computed from production data with stored reference
values. Where these come from independent codes, the tests also check the physics
conventions (gamma-matrix basis, displacements, operator normalisation), which toy data
cannot. They need the
input files in `Data/`, `Hadron_Info/` and `WickDiagrams/`, which are not part of the
repository.

```bash
cd UnitTests
python WD_Unit_Tests.py   # writes the Wick-diagram files used by the tests
python Unit_Tests.py      # numerical regression tests
```

`regression/` holds the same checks as pytest tests for the current package, together with
a few additional ones (currents with unit mode doublets, hermiticity of a correlation matrix,
regeneration of the Wick diagrams in `Basic_Tests.hdf5`). They are additional to the tests in
`test/` and run separately:

```bash
python -m pytest regression
```

They read their input from `regression/data/`: perambulators, mode doublets and triplets,
`Basic_Tests.hdf5` and the hadron-operator files. These files are not part of the repository
because of their size. A test runs only if its files are present and is skipped otherwise.

## License

MIT, see `LICENSE`.
