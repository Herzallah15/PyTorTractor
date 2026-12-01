"""Symbolic part: operator algebra, Wick contraction and the diagram files."""

import h5py
import numpy as np
import pytest
from reference import brute_force_diagrams, diagrams_from_objects, read_diagrams, summed
from toy import quiet, write_wick_file

from pytortractor.wick.contraction import OpTimeSlice
from pytortractor.wick.hadrons import bar, h2, hdrn, mh2, mhdrn
from pytortractor.wick.io import flavor_specifier, merge_hdf5_files, wictrackt_to_np_extractor, writeresults
from pytortractor.wick.states import (DMeson, DMesonC, Delta, Eta, Kaon, KaonC, Nucleon, Phi, Pion, State_Detector,
                                      TwoHadronAnnihilation, colins_reps, normalize_function, sigma, twoHO)


# --------------------------------------------------------------------- operator algebra
def test_flavor_content_of_states():
    assert Pion(1).gqrks() == ["dB", "u"]
    assert Pion(-1).gqrks() == ["uB", "d"] and Pion(-1).gff() == -1
    assert [h.gqrks() for h in Pion(0).gAhdrn()] == [["dB", "d"], ["uB", "u"]]
    assert [h.gff() for h in Pion(0).gAhdrn()] == pytest.approx([2 ** -0.5, -(2 ** -0.5)])
    assert Kaon(1 / 2).gqrks() == ["sB", "u"] and KaonC(-1 / 2).gqrks() == ["uB", "s"]
    assert Nucleon(-1 / 2).gqrks() == ["d", "d", "u"] and Nucleon(-1 / 2).gff() == -1
    assert Phi().gqrks() == ["sB", "s"]
    assert [h.gqrks() for h in Eta().gAhdrn()] == [["uB", "u"], ["dB", "d"]]


def test_d_mesons():
    assert DMeson(1 / 2).gqrks() == ["cB", "u"] and DMeson(-1 / 2).gqrks() == ["cB", "d"]
    assert DMesonC(1 / 2).gqrks() == ["dB", "c"] and DMesonC(-1 / 2).gff() == -1
    assert State_Detector["DMeson"] == State_Detector["DMesonC"] == 1 / 2
    with pytest.raises(TypeError):
        DMeson(1)
    with pytest.raises(TypeError):
        DMesonC(0)


@pytest.mark.parametrize("state", [Pion(1), Kaon(1 / 2), Nucleon(1 / 2), Delta(3 / 2)])
def test_bar_reverses_and_conjugates_the_quarks(state):
    b = bar(state)
    assert b.ghdrn_t() == state.ghdrn_t() + "B" and b.gbarness()
    assert b.gqrks() == [q[:-1] if q.endswith("B") else q + "B" for q in reversed(state.gqrks())]
    with pytest.warns(UserWarning, match="bar of a hadron already in bar"):
        back = quiet(bar, b)
    assert back.ghdrn_t() == state.ghdrn_t() and back.gqrks() == state.gqrks()


def test_bar_of_products_reverses_the_order():
    product = bar(Pion(1) * Kaon(1 / 2))
    assert isinstance(product, h2)
    assert [h.ghdrn_t() for h in product.gAhdrn()] == ["KB", "PiB"]


def test_arithmetic_of_single_hadrons():
    a = hdrn(1, "X", 1, "u", "dB")
    assert (a + a).gff() == 2 and (3 * a).gff() == 3 and (a / 4).gff() == 0.25
    assert (a - a).gff() == 0
    b = hdrn(1, "X", 1, "s", "dB")
    s = a + b
    assert isinstance(s, mhdrn) and s.glngt() == 2
    assert isinstance(s + a, mhdrn) and (s + a).glngt() == 2 and (s + a).gAhdrn()[0].gff() == 2
    assert isinstance(a * b, h2) and isinstance(s * a, mh2)


@pytest.mark.parametrize("rep,A,B", [((1, 1), Pion, Pion), ((1 / 2, 1), Kaon, Pion), ((1 / 2, 1 / 2), Kaon, KaonC)])
def test_two_hadron_states_are_normalised(rep, A, B):
    for I in np.arange(abs(rep[0] - rep[1]), rep[0] + rep[1] + 0.5):
        for I3 in np.arange(-I, I + 0.5):
            state = twoHO(rep=rep, I=float(I), I3=float(I3), A=A, B=B)
            terms = state.gAhdrn() if isinstance(state, mh2) else [state]
            weights = {}
            for t in terms:
                key = tuple(tuple(h.gqrks()) for h in t.gAhdrn())
                weights[key] = weights.get(key, 0) + t.gsprnf()
            assert np.isclose(sum(w ** 2 for w in weights.values()), 1.0), (rep, I, I3)


def test_isospin_two_pion_state():
    """|I=1, I3=1> = (pi+ pi0 - pi0 pi+)/sqrt(2)."""
    state = twoHO(rep=(1, 1), I=1, I3=1, A=Pion, B=Pion)
    weights = {tuple(tuple(h.gqrks()) for h in t.gAhdrn()): t.gsprnf() for t in state.gAhdrn()}
    assert weights == pytest.approx({(("dB", "u"), ("dB", "d")): 0.5, (("dB", "u"), ("uB", "u")): -0.5,
                                     (("dB", "d"), ("dB", "u")): -0.5, (("uB", "u"), ("dB", "u")): 0.5})


def isospin_states():
    for rep in colins_reps:
        for I in np.arange(abs(rep[0] - rep[1]), rep[0] + rep[1] + 0.5):
            for I3 in np.arange(-I, I + 0.5):
                marks = []
                if list(rep) == [1 / 2, 3 / 2] and I == 2 and abs(I3) == 1:
                    marks = [pytest.mark.xfail(strict=True, reason="I3=+1 and I3=-1 entries are swapped")]
                yield pytest.param(list(rep), float(I), float(I3), marks=marks, id=f"{rep[0]}x{rep[1]}-I{I}-I3{I3}")


@pytest.mark.parametrize("rep,I,I3", list(isospin_states()))
def test_clebsch_gordan_tables(rep, I, I3):
    """The isospin tables agree with the exact Clebsch-Gordan coefficients up to an
    overall sign of each state."""
    sympy_cg = pytest.importorskip("sympy.physics.quantum.cg")
    from sympy import nsimplify

    state, factors, norm = TwoHadronAnnihilation(rep=rep, I=I, I3=I3)
    assert len(state) == len(factors)
    assert np.isclose(norm, 1 / np.sqrt(sum(f ** 2 for f in factors)))
    table = {(float(a), float(b)): norm * f for (a, b), f in zip(state, factors)}
    exact = {}
    for m1 in np.arange(-rep[0], rep[0] + 0.5):
        m2 = I3 - m1
        if abs(m2) <= rep[1] + 1e-9:
            value = float(sympy_cg.CG(*(nsimplify(x) for x in (rep[0], m1, rep[1], m2, I, I3))).doit())
            if abs(value) > 1e-12:
                exact[(float(m1), float(m2))] = value
    assert table.keys() == exact.keys()
    first = next(iter(exact))
    sign = np.sign(table[first]) * np.sign(exact[first])
    for key, value in exact.items():
        assert np.isclose(table[key], sign * value)


def test_isospin_table_errors():
    assert normalize_function([3, 4]) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        TwoHadronAnnihilation(rep=[1, 2], I=1, I3=1)
    with pytest.raises(ValueError):
        twoHO(rep=(1, 1), I=1, I3=1, A=Kaon, B=Pion)


# ----------------------------------------------------------------- quarks on time slices
def test_quarks_of_a_pion_on_sink_and_source():
    sink, n = OpTimeSlice(1, Pion(1)).organizeQ(0)
    source, m = OpTimeSlice(0, bar(Pion(1))).organizeQ(n)
    assert (n, m) == (2, 4)
    assert [(q.gflvr(), q.gtm(), q.ghdrn_n(), q.gqrk_hdrn_p(), q.gnmbr()) for q in sink[0]] == \
        [("dB", 1, 0, 0, 0), ("u", 1, 0, 1, 1)]
    assert [(q.gflvr(), q.gtm(), q.ghdrn_n(), q.gqrk_hdrn_p(), q.gnmbr()) for q in source[0]] == \
        [("uB", 0, 0, 1, 2), ("d", 0, 0, 0, 3)]


def test_source_hadrons_are_numbered_in_operator_order():
    source, _ = OpTimeSlice(0, bar(Pion(1) * Kaon(1 / 2))).organizeQ(0)
    assert {(q.ghdrn_n(), q.ghdrn_t()) for q in source[0]} == {(0, "PiB"), (1, "KB")}


# -------------------------------------------------------------------- Wick contraction
MESON_CASES = {
    "pi+": [(1, Pion(1)), (0, bar(Pion(1)))],
    "pi0": [(1, Pion(0)), (0, bar(Pion(0)))],
    "eta": [(1, Eta()), (0, bar(Eta()))],
    "sigma-eta": [(1, sigma(0)), (0, bar(Eta()))],
    "K": [(1, Kaon(1 / 2)), (0, bar(Kaon(1 / 2)))],
    "pipi_I2": [(1, Pion(1) * Pion(1)), (0, bar(Pion(1) * Pion(1)))],
    "pipi_I0": [(1, twoHO(rep=(1, 1), I=0, I3=0, A=Pion, B=Pion)),
                (0, bar(twoHO(rep=(1, 1), I=0, I3=0, A=Pion, B=Pion)))],
    "KKbar": [(1, twoHO(rep=(1 / 2, 1 / 2), I=0, I3=0, A=Kaon, B=KaonC)), (0, bar(Phi()))],
    "pi+pi-": [(1, Pion(1) * Pion(-1)), (0, bar(Pion(1) * Pion(-1)))],
    "J_pi": [(2, Pion(1)), (0, bar(Pion(1)))],
    "pi_J_pi": [(1, Pion(1)), (2, Pion(0)), (0, bar(Pion(1)))],
    "K_J_Kpi": [(1, Kaon(1 / 2)), (2, Pion(0)),
                (0, bar(twoHO(rep=(1 / 2, 1), I=1 / 2, I3=1 / 2, A=Kaon, B=Pion)))],
}


@pytest.mark.parametrize("name", list(MESON_CASES))
def test_meson_contractions_against_brute_force(name):
    slices = MESON_CASES[name]
    ops = [OpTimeSlice(t, op) for t, op in slices]

    def contract():
        product = ops[0] * ops[1]
        for o in ops[2:]:
            product = product * o
        return product.Laudtracto()

    stored = summed(diagrams_from_objects(quiet(contract)))
    full = summed(brute_force_diagrams(*slices))
    assert stored.keys() == full.keys()
    for props, factor in full.items():
        assert abs(stored[props] - factor) < 1e-12


def connected(flavor):
    return frozenset({((1, 0, 1), (0, 0, 1), flavor), ((0, 0, 0), (1, 0, 0), flavor)})


def disconnected(flavor):
    return frozenset({((1, 0, 1), (1, 0, 0), flavor), ((0, 0, 0), (0, 0, 1), flavor)})


@pytest.mark.parametrize("op,expected", [
    (Pion(1), {connected("Light"): -1}),
    (Pion(0), {connected("Light"): -1}),           # disconnected parts cancel (isospin)
    (Eta(), {connected("Light"): -1, disconnected("Light"): 2}),
    (Phi(), {connected("Strange"): -1, disconnected("Strange"): 1}),
    (Kaon(1 / 2), {frozenset({((1, 0, 1), (0, 0, 1), "Light"), ((0, 0, 0), (1, 0, 0), "Strange")}): -1}),
])
def test_single_meson_diagrams_by_hand(op, expected):
    full = summed(brute_force_diagrams((1, op), (0, bar(op))))
    assert full.keys() == expected.keys()
    for props, factor in expected.items():
        assert abs(full[props] - factor) < 1e-12
    stored = summed(diagrams_from_objects(quiet((OpTimeSlice(1, op) * OpTimeSlice(0, bar(op))).Laudtracto)))
    assert stored.keys() == expected.keys()


def test_isospin_forbidden_correlator_has_no_diagrams():
    assert brute_force_diagrams((1, Pion(0)), (0, bar(Eta()))) == []


def test_grassmann_sign_of_a_single_meson():
    [(factor, props)] = brute_force_diagrams((1, Pion(1)), (0, bar(Pion(1))))
    assert factor == -1


# ------------------------------------------------------------------------- diagram files
def test_written_file_layout(tmp_path):
    path = str(tmp_path / "d.h5")
    diagrams = write_wick_file(path, (1, Kaon(1 / 2)), (0, bar(Kaon(1 / 2))))
    with h5py.File(path, "r") as f:
        info = [(s.decode() if isinstance(s, bytes) else s).strip()
                for s in f["Hadron_Information/time_slice_info"][:]]
        assert info == ["Time slice 0: KB(uBs)", "Time slice 1: K(sBu)", "Time slice 2: No Hadrons",
                        "Time slice 3: No Hadrons"]
        assert f["Results"].attrs["number_of_diagrams"] == len(diagrams) == 1
        topology = f["Results/Diagram_0/Topology"][:].tolist()
        assert f["Results/Diagram_0/Factor"][()] == -1
    expected = wictrackt_to_np_extractor(diagrams)[0][0]
    assert topology == expected
    assert sorted(t[2] for t in topology) == [[7, 7, 7], [8, 8, 8]]


def test_written_superposition_labels(tmp_path):
    path = str(tmp_path / "d.h5")
    write_wick_file(path, (1, Pion(0) * Pion(1)), (0, bar(Pion(0) * Pion(1))))
    with h5py.File(path, "r") as f:
        line = f["Hadron_Information/time_slice_info"][1]
        line = line.decode() if isinstance(line, bytes) else line
    assert line.startswith("Time slice 1: [ ") and "+" in line


def test_writer_requires_time_slices(tmp_path):
    diagrams = quiet((OpTimeSlice(1, Pion(1)) * OpTimeSlice(0, bar(Pion(1)))).Laudtracto)
    with pytest.raises(TypeError):
        writeresults(diagrams, Pion(1), path=str(tmp_path / "x.h5"))


def test_flavor_codes():
    assert flavor_specifier("u") == flavor_specifier("dB") == [7, 7, 7]
    assert flavor_specifier("sB") == [8, 8, 8] and flavor_specifier("c") == [9, 9, 9]
    with pytest.raises(ValueError):
        flavor_specifier("b")


def test_merging_diagram_files(tmp_path):
    a, b = str(tmp_path / "pion.h5"), str(tmp_path / "kaon.h5")
    write_wick_file(a, (1, Pion(1)), (0, bar(Pion(1))))
    write_wick_file(b, (1, Kaon(1 / 2)), (0, bar(Kaon(1 / 2))))
    merged = str(tmp_path / "all.h5")
    quiet(merge_hdf5_files, output_path=merged, input_paths=[a, b])
    with h5py.File(merged, "r") as f:
        assert set(f) == {"pion", "kaon"}
    assert read_diagrams(merged, "pion") == read_diagrams(a)
    assert read_diagrams(merged, "kaon") == read_diagrams(b)


def test_bulavision_draws_a_diagram():
    import matplotlib.pyplot as plt

    for slices in (MESON_CASES["pi+"], MESON_CASES["pipi_I2"], MESON_CASES["pi_J_pi"], MESON_CASES["J_pi"]):
        ops = [OpTimeSlice(t, op) for t, op in slices]
        product = ops[0] * ops[1]
        for o in ops[2:]:
            product = product * o
        diagrams = quiet(product.Laudtracto)
        topology = quiet(diagrams[0].bulavision)
        assert topology == diagrams[0].getContraction()
        plt.close("all")


def test_same_diagrams_in_any_operator_order_of_superpositions():
    """Writing an isospin state in a different order gives the same diagrams."""
    a = Pion(1) * Pion(0) - Pion(0) * Pion(1)
    b = -1 * (Pion(0) * Pion(1)) + Pion(1) * Pion(0)
    da = summed(brute_force_diagrams((1, a), (0, bar(Pion(1) * Pion(0)))))
    db = summed(brute_force_diagrams((1, b), (0, bar(Pion(1) * Pion(0)))))
    assert da.keys() == db.keys()
    assert all(abs(da[k] - db[k]) < 1e-12 for k in da)
