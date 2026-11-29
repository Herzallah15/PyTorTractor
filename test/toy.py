"""Toy input data and toy operators for the tests.

All tensors are random complex numbers with a fixed seed, written to HDF5 in the same
layout as the production files:

* ``PerambulatorData/srcTime{t0}_snkTime{t}/srcSpin{j}/snkSpin{i}/{re,im}``
  with ``P[i-1, j-1, a, b]`` = sink spin ``i``, source spin ``j``, sink eigenvector
  ``a``, source eigenvector ``b``;
* ``ModeDoubletData/{key}_t{t}/{re,im}`` with shape ``(N, N)``;
* ``ModeTripletData/{key}_t{t}/{re,im}`` with shape ``(N, N, N)``;
* ``PerambulatorSparseGridData`` (attribute ``Header``) with groups
  ``srcTime{t}_snkTime{tJ}/srcSpin{j}/snkSpin{i}/{re,im}`` of length ``Ngrid*3*N``.

The numpy arrays the files are written from are kept, so that the reference
calculations never go through the loaders of the package.
"""

import contextlib
import io
import itertools
import os

import h5py
import numpy as np

NEV = 4
TIMES = (0, 1, 2, 3)
FLAVORS = ("Light", "Strange")
MOMENTA = ((0, 0, 0), (0, 0, 1), (0, 0, -1), (1, 0, 0))

# sparse grid used for current insertions: 16^3 lattice, grid spacing 4
SG_EXTENT = 16
SG_SPACING = 4
SG_OFFSETS = ((2, 3, 3), (0, 2, 3), (1, 3, 1), (3, 1, 2))

GAMMA_4 = np.diag([1, 1, -1, -1]).astype(complex)
GAMMA_5 = np.block([[np.zeros((2, 2)), np.eye(2)], [np.eye(2), np.zeros((2, 2))]]).astype(complex)


def quiet(function, *args, **kwargs):
    """Call ``function`` without its console output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def crandom(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def mode_key(momentum, ddir="ddir0"):
    px, py, pz = momentum
    return f"px{px}_py{py}_pz{pz}_{ddir}"


def epsilon_triplet(rng, nev, sites=5):
    """Totally antisymmetric triplet: sum_x eps_abc v_i^a(x) v_j^b(x) v_k^c(x)."""
    eps = np.zeros((3, 3, 3))
    for perm in itertools.permutations(range(3)):
        eps[perm] = np.linalg.det(np.eye(3)[list(perm)])
    v = crandom(rng, sites, 3, nev)
    return np.einsum("abc,xai,xbj,xck->ijk", eps, v, v, v)


# ----------------------------------------------------------------------------- writers
def write_perambulators(path, perambs, flat=False):
    """``perambs``: ``{(t_src, t_snk): array (4, 4, N, N)}``."""
    with h5py.File(path, "w") as f:
        for (t0, t), p in perambs.items():
            for i in range(4):
                for j in range(4):
                    g = f.create_group(f"PerambulatorData/srcTime{t0}_snkTime{t}/srcSpin{j + 1}/snkSpin{i + 1}")
                    block = p[i, j].reshape(-1) if flat else p[i, j]
                    g["re"] = block.real
                    g["im"] = block.imag


def write_modes(path, kind, modes, flat=False):
    """``kind``: ``'ModeDoubletData'`` or ``'ModeTripletData'``; ``modes``: ``{group: array}``."""
    with h5py.File(path, "w") as f:
        for name, m in modes.items():
            g = f.create_group(f"{kind}/{name}")
            data = m.reshape(-1) if flat else m
            g["re"] = data.real
            g["im"] = data.imag


def compress_triplet(t, displaced):
    """Independent elements of a triplet in the order of the compressed files."""
    n = t.shape[0]
    if not displaced:
        return np.array([t[a, b, c] for a in range(n) for b in range(a + 1, n) for c in range(b + 1, n)])
    return np.array([t[a, b, c] for a in range(n) for b in range(n) for c in range(b + 1, n)])


def write_sparse(path, sparse, nev, spacing, offsets):
    """``sparse``: ``{(t_src, t_J): array (4, 4, Ngrid, 3, N)}``."""
    flat_offsets = " ".join(str(x) for o in offsets for x in o)
    header = (f"<PerambulatorSparseGridHeader><NumberLaphEigvecs>{nev}</NumberLaphEigvecs>"
              f"<GridSpacing>{spacing}</GridSpacing><Offsets>{flat_offsets}</Offsets>"
              f"</PerambulatorSparseGridHeader>")
    with h5py.File(path, "w") as f:
        root = f.create_group("PerambulatorSparseGridData")
        root.attrs["Header"] = header
        for (t0, tj), p in sparse.items():
            for i in range(4):
                for j in range(4):
                    g = root.create_group(f"srcTime{t0}_snkTime{tj}/srcSpin{j + 1}/snkSpin{i + 1}")
                    g["re"] = p[i, j].reshape(-1).real
                    g["im"] = p[i, j].reshape(-1).imag


# ------------------------------------------------------------------------- toy data set
class ToyData:
    """Random perambulators, modes and sparse grids, in memory and on disk."""

    def __init__(self, directory, seed=2026, nev=NEV, times=TIMES, extent=SG_EXTENT, spacing=SG_SPACING,
                 offsets=SG_OFFSETS):
        self.directory = directory
        self.nev = nev
        self.times = tuple(times)
        self.extent = extent
        self.spacing = spacing
        self.offsets = tuple(offsets)
        self.ngrid = (extent // spacing) ** 3
        rng = np.random.default_rng(seed)

        # perambulators for every ordered pair of time slices (including equal times)
        self.perambs = {fl: {(a, b): crandom(rng, 4, 4, nev, nev) for a in self.times for b in self.times}
                        for fl in FLAVORS}
        # mode doublets: undisplaced for all momenta, displaced (+1 and -1) at zero momentum
        self.doublets = {}
        for p in MOMENTA:
            self.doublets[mode_key(p)] = {t: crandom(rng, nev, nev) for t in self.times}
        for d in ("ddir1", "ddir-1", "ddir2", "ddir-2"):
            self.doublets[mode_key((0, 0, 0), d)] = {t: crandom(rng, nev, nev) for t in self.times}
        # mode triplets: unstructured random tensors, and totally antisymmetric ones
        self.triplets = {mode_key(p): {t: crandom(rng, nev, nev, nev) for t in self.times} for p in MOMENTA}
        self.eps_triplets = {mode_key(p): {t: epsilon_triplet(rng, nev) for t in self.times} for p in MOMENTA}
        # sparse-grid perambulators from every time slice to every current time
        self.sparse = {fl: {(a, b): crandom(rng, 4, 4, self.ngrid, 3, nev) for a in self.times for b in self.times}
                       for fl in FLAVORS}

        self.paths = {}
        for fl in FLAVORS:
            self.paths[f"peram_{fl}"] = os.path.join(directory, f"peram_{fl}.h5")
            write_perambulators(self.paths[f"peram_{fl}"], self.perambs[fl])
            self.paths[f"sparse_{fl}"] = os.path.join(directory, f"sparse_{fl}.h5")
            write_sparse(self.paths[f"sparse_{fl}"], self.sparse[fl], nev, spacing, self.offsets)
        self.paths["doublets"] = os.path.join(directory, "doublets.h5")
        write_modes(self.paths["doublets"], "ModeDoubletData",
                    {f"{k}_t{t}": m for k, d in self.doublets.items() for t, m in d.items()})
        self.paths["triplets"] = os.path.join(directory, "triplets.h5")
        write_modes(self.paths["triplets"], "ModeTripletData",
                    {f"{k}_t{t}": m for k, d in self.triplets.items() for t, m in d.items()})
        self.paths["eps_triplets"] = os.path.join(directory, "eps_triplets.h5")
        write_modes(self.paths["eps_triplets"], "ModeTripletData",
                    {f"{k}_t{t}": m for k, d in self.eps_triplets.items() for t, m in d.items()})

    def load(self):
        """Load everything with the loaders of the package."""
        from pytortractor import PyTor_MDoublet, PyTor_MTriplet, PyTor_Perambulator, PyTor_SG_Perambulator

        extent = (self.extent,) * 3
        self.loaded_perambs = {fl: quiet(PyTor_Perambulator, Path_Perambulator=self.paths[f"peram_{fl}"],
                                         Device="cpu") for fl in FLAVORS}
        self.loaded_perambs["Charm"] = None
        self.loaded_sparse = {fl: quiet(PyTor_SG_Perambulator, Path_Sparse_Grid=self.paths[f"sparse_{fl}"],
                                        LatticeExtent=extent, Device="cpu") for fl in FLAVORS}
        self.loaded_sparse["Charm"] = None
        self.loaded_doublets = quiet(PyTor_MDoublet, Path_ModeDoublet=self.paths["doublets"], Device="cpu")
        self.loaded_triplets = quiet(PyTor_MTriplet, Path_ModeTriplet=self.paths["triplets"], Device="cpu")
        self.loaded_eps_triplets = quiet(PyTor_MTriplet, Path_ModeTriplet=self.paths["eps_triplets"],
                                         Device="cpu")
        return self


# --------------------------------------------------------------------------- operators
class Term:
    """One elemental term of a toy operator."""

    def __init__(self, coefficient, spins, displacement=(0, 0, 0)):
        self.coefficient = complex(coefficient)
        self.spins = tuple(spins)
        self.displacement = tuple(displacement)


def ddir_label(displacement, baryon):
    d = tuple(displacement)
    if d == (0, 0, 0):
        return "ddir0"
    if not baryon:
        return f"ddir{d[1]}"
    if d[1:] == (0, 0):
        return f"ddir{d[0]}"
    if d[0] == 0 and d[2] == 0:
        return f"ddir0_{d[1]}_0"
    return f"ddir00_{d[2]}"


class ToyOperator:
    """A single-hadron operator given by explicit terms instead of an operator file."""

    def __init__(self, position, terms, momentum=(0, 0, 0), baryon=False, scale=1):
        self.position = tuple(position)
        self.terms = list(terms)
        self.momentum = tuple(momentum)
        self.baryon = baryon
        self.scale = scale

    def hadron(self):
        from pytortractor import Hadron

        width = 6 if self.baryon else 5
        coefficients = np.array([t.coefficient for t in self.terms], dtype=complex)
        structures = np.array([list(t.spins) + list(t.displacement) for t in self.terms], dtype=np.int64)
        assert structures.shape[1] == width
        info = (coefficients, structures, len(self.terms), width)
        return Hadron(Hadron_Type="baryon_operators" if self.baryon else "meson_operators",
                      Hadron_Position=self.position, Flavor="toy", Momentum=self.momentum, LGIrrep="A1",
                      Displacement="SS_0", added_hadron_info=info, jF=self.scale)

    def reference_terms(self):
        """Terms as used by the reference evaluator (coefficients include the scale)."""
        return [(self.scale * t.coefficient, t.spins, mode_key(self.momentum, ddir_label(t.displacement, self.baryon)))
                for t in self.terms]


def random_terms(rng, nterms, nquarks, displacements=None):
    terms = []
    seen = set()
    while len(terms) < nterms:
        spins = tuple(int(s) for s in rng.integers(1, 5, size=nquarks))
        disp = (0, 0, 0)
        if displacements:
            disp = displacements[int(rng.integers(len(displacements)))]
        if (spins, disp) in seen:
            continue
        seen.add((spins, disp))
        terms.append(Term(complex(rng.normal(), rng.normal()), spins, disp))
    return terms


# ------------------------------------------------------------------------ Wick diagrams
def write_wick_file(path, *slices):
    """Generate the Wick diagrams of ``slices`` (a list of ``(time slice, operator)``)."""
    from pytortractor.wick.contraction import OpTimeSlice
    from pytortractor.wick.io import writeresults

    ops = [OpTimeSlice(t, op) for t, op in slices]

    def build():
        product = ops[0] * ops[1]
        for o in ops[2:]:
            product = product * o
        diagrams = product.Laudtracto()
        writeresults(diagrams, *ops, path=path)
        return diagrams

    return quiet(build)
