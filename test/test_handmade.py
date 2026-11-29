"""Correlators written out by hand and compared with ``PyCorrTorch``.

Every formula below is derived from Wick's theorem on paper; the diagram files produced
by the package are checked against the same derivation.

Notation: ``P[(t', t)]`` is the perambulator group ``srcTime{t'}_snkTime{t}``,
``Phi[t]`` a mode doublet, ``T[t]`` a mode triplet; source operators are conjugated.
"""

import numpy as np
import pytest
from helpers import assert_close, run_correlator
from reference import read_diagrams
from toy import Term, ToyOperator

from pytortractor.wick.hadrons import bar
from pytortractor.wick.states import Kaon, Nucleon, Pion

TIME_PAIRS = [(0, 0), (0, 1), (0, 3), (2, 1), (3, 0)]


def topology(*props):
    return frozenset(props)


# ------------------------------------------------------------------------------ pion
# pi+ = dbar u: quark 0 is the d antiquark, quark 1 the u quark.  The only diagram is
#   u: sink quark 1 <- source antiquark 1,  d: source quark 0 <- sink antiquark 0
# with Grassmann sign -1 (field order dbar_0 u_1 ubar_2 d_3, pairs (1,2)(3,0)).
PION_DIAGRAM = topology(((1, 0, 1), (0, 0, 1), "Light"), ((0, 0, 0), (1, 0, 0), "Light"))


def pion_by_hand(toy, sink, source, t, t0, flavor="Light"):
    total = 0j
    for c_snk, s_snk, k_snk in sink.reference_terms():
        for c_src, s_src, k_src in source.reference_terms():
            phi_snk = toy.doublets[k_snk][t]
            phi_src = np.conj(toy.doublets[k_src][t0])
            p_u = toy.perambs["Light"][(t0, t)][s_snk[1] - 1, s_src[1] - 1]
            p_d = toy.perambs[flavor][(t, t0)][s_src[0] - 1, s_snk[0] - 1]
            total += c_snk * np.conj(c_src) * np.einsum("ab,mn,bn,ma->", phi_snk, phi_src, p_u, p_d)
    return -total


def test_pion_diagram_file_matches_derivation(wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    assert read_diagrams(path) == [(-1 + 0j, PION_DIAGRAM)]


@pytest.mark.parametrize("t0,t", TIME_PAIRS)
def test_pion_single_term(toy, wick, t0, t):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(1.0, (1, 3))])
    source = ToyOperator((0, 0), [Term(1.0, (3, 1))])
    expected = pion_by_hand(toy, sink, source, t, t0)
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], t, t0), expected)


@pytest.mark.parametrize("t0,t", TIME_PAIRS)
def test_pion_several_terms_complex_coefficients(toy, wick, t0, t):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(0.7 + 0.2j, (1, 3)), Term(-0.4j, (2, 4)), Term(0.1, (4, 4))])
    source = ToyOperator((0, 0), [Term(1.1, (3, 1)), Term(0.3 - 0.5j, (4, 2))])
    expected = pion_by_hand(toy, sink, source, t, t0)
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], t, t0), expected)


@pytest.mark.parametrize("momentum", [(0, 0, 1), (0, 0, -1), (1, 0, 0)])
def test_pion_with_momentum(toy, wick, momentum):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(0.5, (1, 3)), Term(0.25j, (2, 4))], momentum)
    source = ToyOperator((0, 0), [Term(1.0, (3, 1)), Term(-0.5, (4, 2))], momentum)
    expected = pion_by_hand(toy, sink, source, 2, 0)
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], 2, 0), expected)


def test_pion_different_operators_at_sink_and_source(toy, wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(1.0, (1, 1)), Term(2.0, (2, 2))], (0, 0, 1))
    source = ToyOperator((0, 0), [Term(1.0j, (3, 4))], (1, 0, 0))
    expected = pion_by_hand(toy, sink, source, 3, 1)
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], 3, 1), expected)


def test_pion_displaced_operator(toy, wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(1.0, (1, 3), (0, 1, 0)), Term(0.5, (2, 4), (0, 2, 0))])
    source = ToyOperator((0, 0), [Term(1.0, (3, 1), (0, -1, 0))])
    expected = pion_by_hand(toy, sink, source, 1, 0)
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], 1, 0), expected)


def test_pion_operator_scale_factor(toy, wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(1.0, (1, 3))], scale=2.0)
    source = ToyOperator((0, 0), [Term(1.0, (3, 1))], scale=0.5j)
    expected = pion_by_hand(toy, sink, source, 2, 0)
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], 2, 0), expected)


def test_pion_hermiticity_of_source_coefficients(toy, wick):
    """Multiplying the source coefficient by i multiplies the correlator by -i."""
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(1.0, (1, 3))])
    real = run_correlator(toy, path, [sink.hadron(), ToyOperator((0, 0), [Term(1.0, (3, 1))]).hadron()], 2, 0)
    imag = run_correlator(toy, path, [sink.hadron(), ToyOperator((0, 0), [Term(1.0j, (3, 1))]).hadron()], 2, 0)
    assert_close(imag, -1j * real)


# ------------------------------------------------------------------------------ kaon
# K = sbar u: identical to the pion with the d propagator replaced by a strange one.
@pytest.mark.parametrize("t0,t", TIME_PAIRS)
def test_kaon(toy, wick, t0, t):
    path = wick("kaon", (1, Kaon(1 / 2)), (0, bar(Kaon(1 / 2))))
    assert read_diagrams(path) == [(-1 + 0j, topology(((1, 0, 1), (0, 0, 1), "Light"),
                                                     ((0, 0, 0), (1, 0, 0), "Strange")))]
    sink = ToyOperator((1, 0), [Term(0.3, (2, 1)), Term(1.0 - 1.0j, (4, 3))])
    source = ToyOperator((0, 0), [Term(0.8, (1, 2))], (0, 0, 1))
    expected = pion_by_hand(toy, sink, source, t, t0, flavor="Strange")
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], t, t0), expected)


# --------------------------------------------------------------------------- nucleon
# N = u u d.  Wick's theorem gives two diagrams (the two u quarks exchanged) with signs
# -1 and +1.  The package merges them into one diagram with factor -2:
#   u: sink 0 <- source 1,  u: sink 1 <- source 0,  d: sink 2 <- source 2.
NUCLEON_DIAGRAM = topology(((1, 0, 0), (0, 0, 1), "Light"), ((1, 0, 1), (0, 0, 0), "Light"),
                           ((1, 0, 2), (0, 0, 2), "Light"))


def test_nucleon_diagram_file_matches_derivation(wick):
    path = wick("nucleon", (1, Nucleon(1 / 2)), (0, bar(Nucleon(1 / 2))))
    assert read_diagrams(path) == [(-2 + 0j, NUCLEON_DIAGRAM)]


@pytest.mark.parametrize("t0,t", TIME_PAIRS)
def test_nucleon(toy, wick, t0, t):
    path = wick("nucleon", (1, Nucleon(1 / 2)), (0, bar(Nucleon(1 / 2))))
    sink = ToyOperator((1, 0), [Term(1.0, (1, 2, 1)), Term(0.5j, (2, 1, 3))], baryon=True)
    source = ToyOperator((0, 0), [Term(0.7, (1, 2, 1)), Term(-0.2, (3, 4, 2))], baryon=True)
    expected = 0j
    for c_snk, s, k_snk in sink.reference_terms():
        for c_src, r, k_src in source.reference_terms():
            perambs = toy.perambs["Light"][(t0, t)]
            expected += c_snk * np.conj(c_src) * np.einsum(
                "abc,mno,an,bm,co->",
                toy.triplets[k_snk][t], np.conj(toy.triplets[k_src][t0]),
                perambs[s[0] - 1, r[1] - 1], perambs[s[1] - 1, r[0] - 1], perambs[s[2] - 1, r[2] - 1])
    expected *= -2
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], t, t0), expected)


# -------------------------------------------------------------------------- pi+ pi+
# Two pi+ on each time slice.  Field order: sink dbar_0 u_1 dbar_2 u_3, source
# ubar_4 d_5 ubar_6 d_7.  The u quarks pair with the u antiquarks in 2 ways, the d quarks
# with the d antiquarks in 2 ways; the permutation signs are +1, -1, -1, +1.
PIPI_DIAGRAMS = {
    topology(((1, 0, 1), (0, 0, 1), "Light"), ((1, 1, 1), (0, 1, 1), "Light"),
             ((0, 0, 0), (1, 0, 0), "Light"), ((0, 1, 0), (1, 1, 0), "Light")): +1,
    topology(((1, 0, 1), (0, 0, 1), "Light"), ((1, 1, 1), (0, 1, 1), "Light"),
             ((0, 0, 0), (1, 1, 0), "Light"), ((0, 1, 0), (1, 0, 0), "Light")): -1,
    topology(((1, 0, 1), (0, 1, 1), "Light"), ((1, 1, 1), (0, 0, 1), "Light"),
             ((0, 0, 0), (1, 0, 0), "Light"), ((0, 1, 0), (1, 1, 0), "Light")): -1,
    topology(((1, 0, 1), (0, 1, 1), "Light"), ((1, 1, 1), (0, 0, 1), "Light"),
             ((0, 0, 0), (1, 1, 0), "Light"), ((0, 1, 0), (1, 0, 0), "Light")): +1,
}


def test_pipi_diagram_file_matches_derivation(wick):
    path = wick("pipi", (1, Pion(1) * Pion(1)), (0, bar(Pion(1) * Pion(1))))
    assert {props: factor.real for factor, props in read_diagrams(path)} == PIPI_DIAGRAMS


@pytest.mark.parametrize("t0,t", [(0, 2), (1, 3), (3, 3)])
def test_pipi(toy, wick, t0, t):
    path = wick("pipi", (1, Pion(1) * Pion(1)), (0, bar(Pion(1) * Pion(1))))
    ops = [ToyOperator((1, 0), [Term(1.0, (1, 3)), Term(0.5j, (2, 2))], (0, 0, 1)),
           ToyOperator((1, 1), [Term(1.0, (3, 1))], (0, 0, -1)),
           ToyOperator((0, 0), [Term(0.9, (4, 2))], (0, 0, 1)),
           ToyOperator((0, 1), [Term(1.0, (1, 1)), Term(-0.3, (2, 4))], (0, 0, -1))]
    terms = {o.position: o.reference_terms() for o in ops}
    letters = {(1, 0, 0): "a", (1, 0, 1): "b", (1, 1, 0): "c", (1, 1, 1): "d",
               (0, 0, 0): "m", (0, 0, 1): "n", (0, 1, 0): "o", (0, 1, 1): "p"}
    time = {1: t, 0: t0}
    expected = 0j
    for sign, props in [(s, p) for p, s in PIPI_DIAGRAMS.items()]:
        for c10, c11, c00, c01 in np.ndindex(*(len(terms[h]) for h in [(1, 0), (1, 1), (0, 0), (0, 1)])):
            choice = {(1, 0): terms[(1, 0)][c10], (1, 1): terms[(1, 1)][c11],
                      (0, 0): terms[(0, 0)][c00], (0, 1): terms[(0, 1)][c01]}
            coefficient = (choice[(1, 0)][0] * choice[(1, 1)][0]
                           * np.conj(choice[(0, 0)][0]) * np.conj(choice[(0, 1)][0]))
            operands = [toy.doublets[choice[(1, 0)][2]][t], toy.doublets[choice[(1, 1)][2]][t],
                        np.conj(toy.doublets[choice[(0, 0)][2]][t0]), np.conj(toy.doublets[choice[(0, 1)][2]][t0])]
            subscripts = ["ab", "cd", "mn", "op"]
            for q, qb, _ in props:
                s_q, s_qb = choice[q[:2]][1][q[2]], choice[qb[:2]][1][qb[2]]
                operands.append(toy.perambs["Light"][(time[qb[0]], time[q[0]])][s_q - 1, s_qb - 1])
                subscripts.append(letters[q] + letters[qb])
            expected += sign * coefficient * np.einsum(",".join(subscripts) + "->", *operands, optimize="greedy")
    assert_close(run_correlator(toy, path, [o.hadron() for o in ops], t, t0), expected)
