"""Independent reference calculations.

``evaluate`` computes a correlator directly from a list of Wick diagrams: for every
diagram and every combination of elemental operator terms it builds one einsum with
all spin indices fixed.  It only uses the numpy arrays the toy files were written from,
never the clustering, the spin bookkeeping or the loaders of the package.

``brute_force_diagrams`` applies Wick's theorem without any simplification: for every
flavor the quarks are paired with the antiquarks in all possible ways, and every pairing
gets the sign of the permutation of the Grassmann fields.

Conventions (shared with the package, written down here once):

* a propagator from an antiquark on time slice ``T'`` to a quark on time slice ``T`` is
  the perambulator group ``srcTime{T'}_snkTime{T}``, indexed
  ``[spin of quark, spin of antiquark, eigvec of quark, eigvec of antiquark]``;
* operators on the source time slice enter complex conjugated (modes and coefficients);
* the quarks of a hadron index its mode doublet / triplet in their position order;
* a current insertion contracts its two quarks locally: summed over the sparse-grid
  sites and colour, weighted with ``exp(-i 2 pi p.(offset + x) / L)``.
"""

import itertools
import string
from collections import defaultdict

import h5py
import numpy as np

from toy import GAMMA_4, GAMMA_5

FLAVOR_CODES = {7: "Light", 8: "Strange", 9: "Charm"}
FLAVOR_CLASS = {"u": "Light", "d": "Light", "s": "Strange", "c": "Charm"}


# ------------------------------------------------------------------------- diagrams
def read_diagrams(path, sub_path=None):
    """``[(factor, frozenset({(quark position, antiquark position, flavor)}))]`` from a file."""
    out = []
    with h5py.File(path, "r") as f:
        root = f[sub_path] if sub_path else f
        n = root["Results"].attrs["number_of_diagrams"]
        for i in range(n):
            g = root["Results"][f"Diagram_{i}"]
            props = frozenset(
                (tuple(int(x) for x in p[0]), tuple(int(x) for x in p[1]), FLAVOR_CODES[int(p[2][0])])
                for p in g["Topology"][:]
            )
            out.append((complex(g["Factor"][()]), props))
    return out


def diagrams_from_objects(diagrams):
    """Same format as ``read_diagrams`` from the ``dgrm`` objects returned by ``Laudtracto``."""
    out = []
    for d in diagrams:
        props = frozenset(
            ((p.gnbar().gtm(), p.gnbar().ghdrn_n(), p.gnbar().gqrk_hdrn_p()),
             (p.gbar().gtm(), p.gbar().ghdrn_n(), p.gbar().gqrk_hdrn_p()),
             FLAVOR_CLASS[p.gnbar().gflvr()])
            for p in d.gpropagators()
        )
        out.append((complex(d.gff()), props))
    return out


def summed(diagrams, tolerance=1e-12):
    """Diagrams with equal topology added up; vanishing ones removed."""
    total = defaultdict(complex)
    for factor, props in diagrams:
        total[props] += factor
    return {k: v for k, v in total.items() if abs(v) > tolerance}


def inversions(sequence):
    return sum(1 for i in range(len(sequence)) for j in range(i + 1, len(sequence)) if sequence[i] > sequence[j])


def brute_force_diagrams(*slices):
    """Unsimplified Wick contraction of ``slices`` (a list of ``(time slice, operator)``).

    Only the numbering of the quarks is taken from ``OpTimeSlice.organizeQ``.
    """
    from pytortractor.wick.contraction import OpTimeSlice

    lines_per_slice = []
    grassmann = 0
    for t, op in slices:
        lines, grassmann = OpTimeSlice(t, op).organizeQ(grassmann)
        lines_per_slice.append(list(lines.values()))

    result = defaultdict(complex)
    for combination in itertools.product(*lines_per_slice):
        quarks = [q for line in combination for q in line]
        weight = np.prod([q.gff() for q in quarks])
        by_flavor = defaultdict(lambda: ([], []))
        for q in quarks:
            flavor = q.gflvr()
            if flavor.endswith("B"):
                by_flavor[flavor[:-1]][1].append(q)
            else:
                by_flavor[flavor][0].append(q)
        if any(len(qs) != len(qbs) for qs, qbs in by_flavor.values()):
            continue
        choices = [[list(zip(qs, perm)) for perm in itertools.permutations(qbs)]
                   for qs, qbs in by_flavor.values()]
        for pairing in itertools.product(*choices):
            pairs = [pair for flavor_pairs in pairing for pair in flavor_pairs]
            sequence = [x for q, qb in pairs for x in (q.gnmbr(), qb.gnmbr())]
            sign = -1 if inversions(sequence) % 2 else 1
            props = frozenset(
                ((q.gtm(), q.ghdrn_n(), q.gqrk_hdrn_p()), (qb.gtm(), qb.ghdrn_n(), qb.gqrk_hdrn_p()),
                 FLAVOR_CLASS[q.gflvr()])
                for q, qb in pairs
            )
            result[props] += sign * weight
    return [(v, k) for k, v in result.items() if abs(v) > 1e-12]


# ------------------------------------------------------------------------ evaluation
def sparse_exchanged(sparse_block):
    """Backward sparse-grid perambulator from gamma_5 gamma_4 hermiticity."""
    gm = GAMMA_5 @ GAMMA_4
    m = np.einsum("ij,jn...,nk->ik...", gm, sparse_block, gm)
    return np.conj(np.swapaxes(m, 0, 1))


def grid_phase(momentum, offset, extent, spacing):
    """``exp(-i 2 pi p.(offset + x) / L)`` on the sparse grid, x running fastest."""
    n = extent // spacing
    phases = []
    for z in range(n):
        for y in range(n):
            for x in range(n):
                coordinate = (offset[0] + x * spacing, offset[1] + y * spacing, offset[2] + z * spacing)
                phases.append(np.exp(-2j * np.pi * sum(p * c for p, c in zip(momentum, coordinate)) / extent))
    return np.array(phases)


def evaluate(diagrams, operators, toy, times, triplets=None, current_momenta=None, extent=None, spacing=None):
    """Correlator from explicit Wick diagrams.

    ``operators``  ``{hadron position: [(coefficient, spins, mode key), ...]}``
    ``times``      ``{1: sink time, 0: source time, 2: current time}``
    ``triplets``   which triplets to use (default ``toy.triplets``)
    ``current_momenta``  ``{current hadron position: momentum}``
    """
    triplets = toy.triplets if triplets is None else triplets
    current_momenta = current_momenta or {}
    extent = toy.extent if extent is None else extent
    spacing = toy.spacing if spacing is None else spacing
    total = 0j
    for factor, props in diagrams:
        hadrons = sorted({q[:2] for p in props for q in p[:2]})
        letters = iter(string.ascii_letters)
        quark_letter = {}
        for p in props:
            for q in p[:2]:
                if q[0] in (0, 1):
                    quark_letter[q] = next(letters)
        site_letter = {h: next(letters) for h in hadrons if h[0] in (2, 3)}
        colour_letter = {h: next(letters) for h in hadrons if h[0] in (2, 3)}

        amplitude = 0j
        for combination in itertools.product(*(operators[h] for h in hadrons)):
            term = dict(zip(hadrons, combination))
            coefficient = 1
            subscripts, operands = [], []
            for h in hadrons:
                c, spins, key = term[h]
                coefficient *= np.conj(c) if h[0] == 0 else c
                if h[0] in (0, 1):
                    table = triplets if len(spins) == 3 else toy.doublets
                    mode = table[key][times[h[0]]]
                    operands.append(np.conj(mode) if h[0] == 0 else mode)
                    subscripts.append("".join(quark_letter[h + (i,)] for i in range(len(spins))))
                else:
                    offset = toy.offsets[times[h[0]]]
                    operands.append(grid_phase(current_momenta[h], offset, extent, spacing))
                    subscripts.append(site_letter[h])

            def spin(q):
                return term[q[:2]][1][q[2]] - 1

            for q, qb, flavor in props:
                if q[0] in (0, 1) and qb[0] in (0, 1):
                    block = toy.perambs[flavor][(times[qb[0]], times[q[0]])][spin(q), spin(qb)]
                    operands.append(block)
                    subscripts.append(quark_letter[q] + quark_letter[qb])
                elif q[0] in (2, 3):
                    block = toy.sparse[flavor][(times[qb[0]], times[q[0]])]
                    operands.append(block[spin(q), spin(qb)])
                    subscripts.append(site_letter[q[:2]] + colour_letter[q[:2]] + quark_letter[qb])
                else:
                    block = sparse_exchanged(toy.sparse[flavor][(times[q[0]], times[qb[0]])])
                    operands.append(block[spin(q), spin(qb)])
                    subscripts.append(site_letter[qb[:2]] + colour_letter[qb[:2]] + quark_letter[q])
            value = np.einsum(",".join(subscripts) + "->", *operands, optimize="greedy")
            amplitude += coefficient * value
        total += factor * amplitude
    return total
