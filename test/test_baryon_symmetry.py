"""The baryon simplification of the Wick contraction.

For baryons the package merges Wick diagrams that differ by an exchange of identical
quarks inside a baryon.  This is exact when the operators have the symmetry of real
baryon operators: mode triplets totally antisymmetric in the eigenvector indices
(epsilon tensor) and coefficients symmetric under the exchange of the spins of
identical quarks.  These tests check

* the merged diagrams against the unsimplified Wick contraction for such operators,
* that the merge really relies on this symmetry (results differ without it),
* ``PyCorrTorch`` against the unsimplified Wick contraction.
"""

import itertools

import numpy as np
import pytest
from helpers import assert_close, run_correlator
from reference import brute_force_diagrams, evaluate, read_diagrams
from toy import Term, ToyOperator, random_terms

from pytortractor.wick.hadrons import bar
from pytortractor.wick.states import Delta, Lambda, Nucleon, Omega, Pion, Sigma, Xi

ALL = list(itertools.permutations(range(3)))
FIRST_TWO = [(0, 1, 2), (1, 0, 2)]

# baryon, permutations of the quark positions that exchange identical quarks
BARYONS = {
    "proton": (Nucleon(1 / 2), FIRST_TWO),
    "neutron": (Nucleon(-1 / 2), FIRST_TWO),
    "Sigma+": (Sigma(1), FIRST_TWO),
    "Xi0": (Xi(1 / 2), FIRST_TWO),
    "Delta++": (Delta(3 / 2), ALL),
    "Delta-": (Delta(-3 / 2), ALL),
    "Omega": (Omega(), ALL),
    "Lambda": (Lambda(), [(0, 1, 2)]),
}


def symmetric_terms(rng, n, permutations):
    terms = {}
    while len(terms) < n * len(permutations):
        spins = tuple(int(x) for x in rng.integers(1, 5, 3))
        c = complex(rng.normal(), rng.normal())
        for p in permutations:
            terms.setdefault(tuple(spins[i] for i in p), c)
    return [Term(c, s) for s, c in terms.items()]


def operators(rng, permutations, symmetric):
    def make(position):
        terms = symmetric_terms(rng, 2, permutations) if symmetric else random_terms(rng, 3, 3)
        return ToyOperator(position, terms, baryon=True)

    return [make((1, 0)), make((0, 0))]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("name", list(BARYONS))
def test_simplified_equals_full_wick_for_symmetric_operators(toy, wick, name, seed):
    baryon, permutations = BARYONS[name]
    slices = [(1, baryon), (0, bar(baryon))]
    path = wick(f"sym_{name}", *slices)
    ops = operators(np.random.default_rng([seed, len(name)]), permutations, symmetric=True)
    terms = {o.position: o.reference_terms() for o in ops}
    for t0, t in [(0, 2), (3, 1)]:
        times = {1: t, 0: t0}
        full = evaluate(brute_force_diagrams(*slices), terms, toy, times, triplets=toy.eps_triplets)
        simplified = evaluate(read_diagrams(path), terms, toy, times, triplets=toy.eps_triplets)
        assert_close(simplified, full)
        got = run_correlator(toy, path, [o.hadron() for o in ops], t, t0, triplets=toy.loaded_eps_triplets)
        assert_close(got, full)


@pytest.mark.parametrize("name", [n for n, (_, p) in BARYONS.items() if len(p) > 1])
def test_simplification_relies_on_the_symmetry(toy, wick, name):
    baryon, permutations = BARYONS[name]
    slices = [(1, baryon), (0, bar(baryon))]
    path = wick(f"sym_{name}", *slices)
    ops = operators(np.random.default_rng(99), permutations, symmetric=False)
    terms = {o.position: o.reference_terms() for o in ops}
    full = evaluate(brute_force_diagrams(*slices), terms, toy, {1: 2, 0: 0}, triplets=toy.eps_triplets)
    simplified = evaluate(read_diagrams(path), terms, toy, {1: 2, 0: 0}, triplets=toy.eps_triplets)
    assert abs(simplified - full) > 1e-6 * abs(full)


@pytest.mark.parametrize("name,n_full", [("proton", 2), ("Sigma+", 2), ("Xi0", 2), ("Delta++", 6), ("Omega", 6),
                                         ("Lambda", 1)])
def test_number_of_diagrams(wick, name, n_full):
    baryon, _ = BARYONS[name]
    slices = [(1, baryon), (0, bar(baryon))]
    assert len(brute_force_diagrams(*slices)) == n_full
    assert len(read_diagrams(wick(f"sym_{name}", *slices))) == 1


def test_nucleon_pion_with_symmetric_nucleon(toy, wick):
    """Two-hadron operators containing a baryon: simplified diagrams against Wick."""
    op = Nucleon(1 / 2) * Pion(1)
    slices = [(1, op), (0, bar(op))]
    path = wick("sym_Npi", *slices)
    rng = np.random.default_rng(12)
    ops = [ToyOperator((1, 0), symmetric_terms(rng, 1, FIRST_TWO), baryon=True),
           ToyOperator((1, 1), random_terms(rng, 2, 2), (0, 0, 1)),
           ToyOperator((0, 0), symmetric_terms(rng, 1, FIRST_TWO), baryon=True),
           ToyOperator((0, 1), random_terms(rng, 1, 2), (0, 0, 1))]
    terms = {o.position: o.reference_terms() for o in ops}
    full = evaluate(brute_force_diagrams(*slices), terms, toy, {1: 2, 0: 1}, triplets=toy.eps_triplets)
    got = run_correlator(toy, path, [o.hadron() for o in ops], 2, 1, triplets=toy.loaded_eps_triplets)
    assert_close(got, full)
