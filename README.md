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
   doublets/triplets as one `einsum` with a cached contraction path, in which every
   hadron and every perambulator enters once (see [Performance](#performance)).
   Sparse-grid perambulators are supported for current insertions. Many sink times (or
   current times) can be evaluated in one call.

## Repository layout

```
pytortractor/          the package
├── wick/              symbolic operators, Wick contraction, diagram I/O and plotting
├── clustering/        diagrams -> connected, de-duplicated tensor contractions
├── operators/         hadron operators with explicit spin/displacement structure
├── loaders/           HDF5 -> torch: perambulators, mode doublets/triplets, device choice
├── contraction/       numerical evaluation of correlators
├── indices.py         einsum index conventions
├── logs.py            status messages (set_verbose)
└── legacy.py          flat namespace used by version_1 scripts
Source/                entry points with the version_1 module names
test/                  unit tests on toy data (pytest)
UnitTests/             regression tests against reference values (need the production data)
regression/            additional tests on production data (pytest, run separately)
benchmarks/            time and memory of the contraction engines on toy data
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
| `contraction.factorized` | the factorized engine (default): one `einsum` per cluster, reuse of clusters between terms, batched time slices |
| `contraction.single`, `contraction.plan` | the stacked engine: `PyCorrTorch_SingleCor` and the stacked tensors of a cluster |
| `contraction.settings` | choice of the engine (`set_default_engine`) |
| `contraction.paths`, `contraction.cache` | cached contraction paths, cluster layouts, operator terms and prepared correlators |
| `logs` | status messages (`set_verbose`) |

## Installation

From PyPI:

```bash
pip install pytortractor            # numpy, torch, h5py, opt_einsum
pip install "pytortractor[plot]"    # additionally matplotlib, for drawing diagrams
```

`pip` installs the default build of PyTorch for your platform. For a particular build,
e.g. one matching the CUDA version of a cluster, install `torch` first as described on
pytorch.org and then `pytortractor`.

From a clone of the repository, e.g. to run the tests:

```bash
git clone https://github.com/Herzallah15/PyTorTractor.git
cd PyTorTractor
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

or, for all sink times at once (one value per sink time, as a numpy array):

```python
C = PyCorrTorch(SinkTime=range(8), SourceTime=0, Hadrons=hadrons,
                Path_Wicktract="WickDiagrams/pion_pion.hdf5"
                ).TorchTractor(All_Perambulators=perambulators, ModeDoublets=mode_doublets)
```

A sequence is also accepted for `current_time` (three-point functions), but not for both
at the same time. `CT.py` shows a complete job that evaluates a correlation matrix for
blocks of sink times: for every configuration and source time, the perambulators and
modes of a block are read once and all matrix elements are evaluated for the whole block.

Two- and three-hadron operators (`TwoHadron`, `ThreeHadron`) read the momenta, irrep
rows and coefficients of their terms from the operator files
(`meson_meson_operators.h5`, ...). The files of K Kbar operators list both orders of
the K and the Kbar; the terms in the order opposite to `Hadron1, Hadron2` enter with
the sign (-1)^(1-I), where I is the isospin of the K Kbar pair (see the README of the
operator files). It is passed as `TwoHadron(..., isospin=0)` or `isospin=1`, and as
`ThreeHadron(..., pair_isospin=...)` if hadrons 1 and 2 are a K and a Kbar;
`Hadrons_from_Strings` takes it from the name of the operator (`isosinglet_kaon_kbar`,
`isotriplet_kaon_kbar`). An operator that needs it raises an error without it.

Status messages (progress of the Wick contraction, operator paths, loaders, finished
correlators) are not printed by default; `pytortractor.set_verbose()` prints them,
`set_verbose(False)` switches them off again. They go through the standard `logging`
module (logger `"pytortractor"`). `get_best_device` prints the device it chooses only
with `verbose=True`.

All numbers are complex128 by default: the loaders (`cplx128=True`), `get_best_device`
and the contractions. complex64 is used only when it is asked for explicitly, see
[Precision](#precision).

## Performance

### Contraction engines

Every hadron operator is a sum of elemental terms (spin indices, coefficient, mode
doublet or triplet), and a cluster of a Wick diagram is a sum over the terms of all its
hadrons. There are two engines to evaluate it:

- **factorized** (default, `contraction/factorized.py`): every hadron enters the
  cluster's `einsum` once, as a tensor over its own terms with the perambulators gathered
  on these terms, or with explicit spin indices; the cheaper form is chosen per cluster
  from the estimated cost. Every perambulator enters once. The layout of the clusters is
  built once per Wick-diagram file. Within one evaluation a cluster is contracted once for
  every distinct set of operators, also when it appears in several terms of multi-hadron
  operators or with the hadrons of a time slice numbered differently. Finding these
  distinct contractions is vectorised: for three-pion operators with 48 terms on each side
  (652,032 cluster instances in the 3π → 3π diagrams) it takes 0.7 s and leaves
  74,610 contractions.
- **stacked** (version 2.0, `contraction/single.py`, `contraction/plan.py`): every
  combination of the terms of all hadrons of a cluster is enumerated and the
  perambulators are stacked once per combination. Memory and bookkeeping grow with the
  product of the numbers of terms, e.g. 4^6 = 4096 combinations for six pions with four
  spin terms each.

Both give the same correlators up to rounding (relative differences of about 1e-15).
The engine is chosen with `pytortractor.set_default_engine("stacked")`, per correlator
with `PyCorrTorch(..., engine="stacked")`, or with the environment variable
`PYTORTRACTOR_ENGINE`.

Time per (sink, source) pair after the first one and additional memory, on toy data
with 2 CPU threads and complex128 (pions with four spin terms, nucleons with eight; the
three-pion rows use the 304 diagrams of `WickDiagrams/3Pi_3Pi.hdf5`).
`benchmarks/benchmark_engines.py` measures these numbers on your machine, e.g.
`python benchmarks/benchmark_engines.py --cases 3pi --nev 32 --wick-3pi WickDiagrams/3Pi_3Pi.hdf5`.
Diagram files are not part of the repository; without `--wick-3pi` the script generates
the diagrams of π⁺π⁺π⁺, which are fewer, so its three-pion times are shorter
than in the table:

| correlator | N_ev | stacked | factorized |
|---|---|---|---|
| π → π | 64 | 3 ms | 2 ms |
| ππ → ππ (I = 1) | 64 | 3.8 s, 950 MB | 0.022 s, 4 MB |
| 3π → 3π, one product of single-pion operators | 16 | 9.6 s, 1.4 GB | 0.16 s, 10 MB |
| 3π → 3π, one product of single-pion operators | 32 | 68 s, 2.0 GB | 0.41 s, 10 MB |
| 3π → 3π, 6 x 6 terms of three-pion operators | 32 | not feasible: about 30 s and 1.4 GB of set-up per term, kept for all 36 terms | 0.66 s, 6 MB |
| ππN → ππN, one product | 16 | 60 s, 4.8 GB | 0.18 s, 17 MB |

The first evaluation of a diagram file takes a few seconds more (clustering, layouts and
contraction paths); it is reused for all further time pairs.

### Many time slices at once

With a sequence of sink times (or current times) all of them are contracted together
with an extra batch index, in chunks that fit into memory: 60 % of the free GPU memory or
half of the available RAM by default. Options of `TorchTractor` (factorized engine):

| option | meaning |
|---|---|
| `max_batch=n` | at most `n` time slices of a sequence at once |
| `memory_limit=bytes` | memory a chunk of time slices may use |
| `share_intermediates=True` | reuse intermediate products between clusters (faster, more memory) |
| `compute_dtype=...` | precision of the contractions; default: the precision of the data, i.e. complex128 with the default loaders (see [Precision](#precision)) |

If memory still runs out, the chunk is halved, and a single contraction is split into
slices of its largest summed index. For the 36-term 3π → 3π correlator above
with 16 eigenvectors, 8 sink times take 0.74 s as one sequence and 2.0 s one by one.

The values of a sequence agree with those of single time slices up to rounding. Their last
digits can depend on how many time slices are contracted together, which by default
depends on the free memory; pass `max_batch` for results that are reproducible bit for bit.

### Precision

Everything is complex128 unless single precision is requested explicitly:

- the loaders `PyTor_Perambulator`, `PyTor_SG_Perambulator`, `PyTor_MDoublet` and
  `PyTor_MTriplet` read the data as complex128 (`cplx128=True`), and
  `get_best_device(cplx128=True)` does not choose Apple MPS, which has no complex128;
- the contractions run in the precision of the data: complex128, unless all the data were
  loaded with `cplx128=False`; the factorized engine contracts data of mixed precision in
  complex128 (the stacked engine requires one precision for all data);
- correlators are returned as complex128 numbers or numpy arrays.

complex64 has to be chosen by hand: load the data with `cplx128=False`, or pass
`compute_dtype=torch.complex64` to `TorchTractor`. It halves the memory and is much faster
on most GPUs; on toy data the correlators differ from double precision by about 1e-7
relative. Whether this is good enough, e.g. for strongly cancelling diagrams at large time
separations, has to be checked for each application.

### Reuse across time pairs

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

Cached objects are identified by the path, modification time and size of their input
files and by all operator parameters, so input files that are rewritten are read again.
A file replaced by a different one of the same size and modification time (e.g. copied
with `cp -p` or `rsync -t`) is not noticed; call `clear_caches()` after such a
replacement. Tensors built from
the perambulators and modes are never kept beyond one evaluation. The caches can be
inspected and controlled:

```python
import pytortractor as ptt

ptt.cache_info()                 # entries, hits and misses
ptt.set_cache_size(setups=4096)  # number of prepared correlators kept in memory (stacked engine)
ptt.set_cache_size(plans=64, operator_terms=4096)  # cluster layouts / operator terms (factorized engine)
ptt.clear_caches()
ptt.set_cache_enabled(False)     # recompute everything for every time pair
```

## Version 1

`version_1/` contains the previous implementation, a flat directory of modules
(`Source/`) used through star-imports. Scripts written for it run with the current
version: `sys.path.append(".../Source")` followed by `from PyTorTractor import *`,
or `%run ../Source/PyTorTractor.py` in a notebook, provides the same names. One change
is needed in such scripts: a `TwoHadron` of a K and a Kbar needs `isospin=0` or
`isospin=1`, and a `ThreeHadron` whose hadrons 1 and 2 are a K and a Kbar listed in both
orders needs `pair_isospin=0` or `pair_isospin=1` (see [Usage](#usage)); without it the
operator raises an error. `version_1/` itself is kept unchanged. Compared with
version_1, duplicated and unused code was removed, the modules were organised into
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
| correlators written out by hand from Wick's theorem (pion, kaon, nucleon, π⁺π⁺) | the diagram files and the full numerical result for simple cases |
| an independent evaluator (`test/reference.py`) that contracts every Wick diagram as a single `einsum` with explicit spin sums | about 40 correlators with random operators: one and two hadrons, mesons and baryons, disconnected diagrams, three-point functions |
| an unsimplified Wick contraction (`reference.brute_force_diagrams`) that sums over all quark pairings with their permutation signs | the generated diagrams of mesons, and the merging of baryon diagrams, which is exact for operators with the symmetry of real baryon operators |
| exact Clebsch-Gordan coefficients (sympy) | the isospin tables used for two-hadron operators |

Further tests cover the individual parts: HDF5 layouts and loaders, the γ₅
reconstruction of backward perambulators, compressed mode triplets, naming of momenta
and displacements, operator files (including the isospin-dependent sign of K Kbar
terms) and correlator strings, clustering of diagrams, reuse
of prepared correlators across time slices, the out-of-memory fallback, and the entry
points used by scripts written for version_1.

The two contraction engines are checked against each other on every toy correlator and
against the reference evaluator on three-hadron correlators, also with multi-term
three-hadron operators (`test/test_engine.py`), together with sequences of time slices,
the reuse of clusters, caches, options and the out-of-memory fallback. All other tests
use the default engine; `python -m pytest test --engine=stacked` runs them with the
stacked engine.

Known problems of the code are recorded in `test/test_known_issues.py` as tests that
describe the correct behaviour and are marked `xfail(strict=True)`. They are reported as
expected failures and turn into errors once a problem is fixed:

- two entries of the isospin table for 1/2 ⊗ 3/2 (I = 2, I₃ = ±1) are swapped;
- sparse-grid coordinates are correct only for lattice extent = (grid spacing)², which affects current insertions with non-zero momentum on other lattices;
- with the stacked engine, operators whose terms have different displacements in unequal
  numbers cannot be stacked (the factorized engine handles them);
- a correlator without Wick diagrams (e.g. ⟨π⁰ η̄⟩) raises an error instead of returning zero;
- `Use_Triplet_Identity` produces wrong group names for displaced triplets without `dlen`;
- a few methods of the symbolic operator algebra are broken: `h4.__eq__`, the products `mh2 * mhdrn`,
  `mhdrn * h2` and `hdrn * mh3`, and `qrk.ghadron`.

### Running

```bash
pip install -e ".[test]"
python -m pytest test                   # about 35 s on a laptop CPU: 660 passed, 11 xfailed
python -m pytest test --engine=stacked  # the same tests with the stacked engine
python -m pytest test -k nucleon        # a subset
```

`python -m pytest` in the repository root runs the same tests as `python -m pytest test`.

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
python -m pytest regression --engine=stacked     # with the stacked contraction engine
python -m pytest regression --tolerance-report   # how much of its tolerance each check uses
```

They read their input from `regression/data/`: perambulators, mode doublets and triplets,
`Basic_Tests.hdf5` and the hadron-operator files. These files are not part of the repository
because of their size. A test runs only if its files are present and is skipped otherwise.

Some reference values are compared with a tolerance of a few units in the last place, so
any change in the order of the floating-point operations shows up in them. With the
factorized engine the closest such check uses 17 % of its tolerance (stacked engine: 10 %;
measured on a CPU); on a GPU the results move by a similar amount.

## License

MIT, see `LICENSE`.
