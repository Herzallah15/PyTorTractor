"""Known problems of the current code.

Each test describes the correct behaviour and is marked ``xfail(strict=True)``: the
suite stays green while the problem exists, and the test turns red as soon as the
problem is fixed, as a reminder to remove the marker.  The isospin table entries that
are swapped are covered in ``test_wick.py::test_clebsch_gordan_tables``.
"""

import numpy as np
import pytest
from helpers import assert_close, run_correlator
from reference import evaluate, read_diagrams
from toy import Term, ToyData, ToyOperator, crandom, quiet, random_terms, write_modes, write_wick_file

from pytortractor import PyTor_MTriplet
from pytortractor.wick.hadrons import bar, h4, hdrn, mh3
from pytortractor.wick.states import Eta, Pion


@pytest.mark.xfail(strict=True, raises=RuntimeError,
                   reason="stacked engine: terms with different displacements in unequal numbers cannot be stacked")
def test_operator_with_unequal_numbers_of_displacements(toy, wick):
    """Only the stacked engine; the factorized engine handles such operators
    (``test_engine.py::test_operator_with_unequal_numbers_of_displacements``)."""
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(1.0, (1, 3), (0, 1, 0)), Term(0.5, (2, 4), (0, 1, 0)), Term(0.3, (1, 1))])
    source = ToyOperator((0, 0), [Term(1.0, (3, 1))])
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in (sink, source)}, toy,
                        {1: 2, 0: 0})
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], 2, 0, engine="stacked"), expected)


@pytest.mark.xfail(strict=True, raises=IndexError, reason="a diagram file without diagrams cannot be read")
def test_correlator_that_vanishes_identically(toy, tmp_path):
    """<pi0 eta> vanishes by isospin; the result should be 0."""
    path = str(tmp_path / "pi0_eta.h5")
    write_wick_file(path, (1, Pion(0)), (0, bar(Eta())))
    ops = [ToyOperator((1, 0), [Term(1.0, (1, 1))]), ToyOperator((0, 0), [Term(1.0, (1, 1))])]
    assert run_correlator(toy, path, [o.hadron() for o in ops], 2, 0) == 0


@pytest.mark.xfail(strict=True, reason="without dlen the constructed names contain '__'")
def test_triplet_identity_without_dlen(tmp_path):
    path = str(tmp_path / "t.h5")
    write_modes(path, "ModeTripletData", {"px0_py0_pz0_ddir2_t0": crandom(np.random.default_rng(0), 4, 4, 4)})
    loaded = quiet(PyTor_MTriplet, Path_ModeTriplet=path, Device="cpu", Use_Triplet_Identity=True)
    assert {"px0_py0_pz0_ddir0_2_0_t0", "px0_py0_pz0_ddir00_2_t0"} <= set(loaded)


@pytest.mark.xfail(strict=True, reason="grid coordinates are scaled by L/spacing instead of the spacing")
def test_current_phase_when_extent_is_not_spacing_squared(tmp_path):
    toy = ToyData(str(tmp_path), seed=5, extent=8, spacing=4).load()
    path = str(tmp_path / "j.h5")
    write_wick_file(path, (2, Pion(1)), (0, bar(Pion(1))))
    rng = np.random.default_rng(0)
    ops = [ToyOperator((2, 0), random_terms(rng, 1, 2), (0, 0, 1)), ToyOperator((0, 0), random_terms(rng, 1, 2))]
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, {2: 1, 0: 0},
                        current_momenta={(2, 0): (0, 0, 1)})
    assert_close(run_correlator(toy, path, [o.hadron() for o in ops], None, 0, 1), expected)


def four_pions():
    return Pion(1) * (Pion(1) * (Pion(1) * Pion(1)))


@pytest.mark.xfail(strict=True, reason="h4.__eq__ checks isinstance(other, h3)")
def test_four_hadron_operator_equals_itself():
    state = four_pions()
    assert isinstance(state, h4)
    assert state == state


@pytest.mark.xfail(strict=True, raises=NameError, reason="mh2 * mhdrn refers to the undefined name mh1")
def test_superposition_of_pairs_times_superposition():
    pairs = Pion(0) * Pion(1)
    assert (pairs * Pion(0)) is not None


@pytest.mark.xfail(strict=True, raises=NameError, reason="mhdrn * h2 uses the undefined variable totalngth")
def test_superposition_times_pair():
    assert (Pion(0) * (Pion(1) * Pion(1))) is not None


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="hdrn * mh3 calls glngt() on a single hadron")
def test_hadron_times_superposition_of_triples():
    triples = Pion(0) * Pion(1) * Pion(1)
    assert isinstance(triples, mh3)
    assert (Pion(1) * triples) is not None


@pytest.mark.xfail(strict=True, raises=TypeError, reason="qrk.ghadron() is defined without self")
def test_quark_knows_its_hadron():
    quark = hdrn(1, "Pi", 1, "dB", "u").O()[0]
    assert quark.ghadron().ghdrn_t() == "Pi"
