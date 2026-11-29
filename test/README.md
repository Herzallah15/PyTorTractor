# Tests

```bash
pip install -e ".[test]"   # matplotlib, pytest, sympy
python -m pytest test        # from the repository root, about 15 s on a laptop CPU
```

The tests need no external data: all perambulators, mode doublets/triplets and
sparse-grid perambulators are random toy tensors with fixed seeds (N_ev = 4, four time
slices, light and strange quarks), generated on the fly in the HDF5 layout of the
production files and read back with the loaders of the package.

## How correlators are checked

* `test_handmade.py`: correlators written out by hand from Wick's theorem (pion, kaon,
  nucleon, pi+ pi+), including the derivation of the diagram files.
* `test_correlators.py`: about 40 correlators (1 -> 1, 1 <-> 2 and 2 -> 2 hadrons,
  mesons and baryons) with random operators, compared with an independent reference
  evaluator (`reference.py`) that contracts every Wick diagram as a single einsum with
  explicit spin sums, without the clustering and spin bookkeeping of the package.
* `test_currents.py`: three-point functions and current insertions on the sparse grid.
* `test_baryon_symmetry.py`: the baryon simplification of the Wick contraction against
  the unsimplified contraction (`reference.brute_force_diagrams`).

## Other test modules

| module | content |
|---|---|
| `test_loaders.py` | HDF5 layouts, gamma_5 reconstruction, doublet/triplet identities, compressed triplets |
| `test_naming.py` | momentum and displacement labels, index letters |
| `test_operators.py` | single- and multi-hadron operators, operator files, correlator strings |
| `test_wick.py` | operator algebra, Wick contraction, isospin tables, diagram files |
| `test_clustering.py` | connected pieces of diagrams and their merging |
| `test_cache.py` | reuse of clustered diagrams and prepared correlators |
| `test_contraction_internals.py` | contraction paths, cluster plans, out-of-memory fallback |
| `test_legacy.py` | scripts written for version_1 (`Source/` modules) |
| `test_known_issues.py` | known problems, marked `xfail(strict=True)` |

Tests marked `xfail` document known problems; they fail as expected and turn red once
the problem is fixed, as a reminder to remove the marker.

`toy.py` holds the toy data and toy operators, `reference.py` the reference
calculations, `helpers.py` the call into `PyCorrTorch`.
