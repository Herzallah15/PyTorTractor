"""The factorized contraction engine (``pytortractor/contraction/factorized.py``).

* agreement with the stacked engine on every toy correlator of ``test_correlators.py``;
* three-hadron correlators, also with multi-term three-hadron operators, against the
  reference evaluator;
* reuse of clusters between terms and relabelled hadrons;
* sequences of sink times and current times (batched evaluation);
* caches, options, error messages and the out-of-memory fallback.
"""

import os

import numpy as np
import pytest
import torch
from helpers import assert_close, run_correlator
from reference import evaluate, read_diagrams
from test_correlators import CORRELATORS, operators_for, wick_path
from test_operators import write_multi_info, write_single_info
from toy import Term, ToyData, ToyOperator, quiet, random_terms

import pytortractor
from pytortractor import Hadron, PyCorrTorch, PyTor_MDoublet, PyTor_Perambulator, ThreeHadron
from pytortractor.contraction import factorized
from pytortractor.wick.hadrons import bar
from pytortractor.wick.states import Kaon, Nucleon, Pion, twoHO

M, B = "meson", "baryon"


def correlator(toy, path, hadrons, t, t0, tj=None, engine="factorized", **options):
    """Like ``run_correlator``, for operators given as ``Hadron``/``TwoHadron``/``ThreeHadron`` objects."""
    c = quiet(PyCorrTorch, SinkTime=t, SourceTime=t0, current_time=tj, Hadrons=hadrons, Path_Wicktract=path,
              engine=engine)
    return quiet(c.TorchTractor, All_Perambulators=toy.loaded_perambs, ModeDoublets=toy.loaded_doublets,
                 ModeTriplets=toy.loaded_triplets, all_SG_perambulators=toy.loaded_sparse, **options)


def reference_terms(hadron):
    """``[(coefficient, spins, mode key)]`` of a ``Hadron`` for ``reference.evaluate``."""
    position = hadron.getHadron_Position()
    out = []
    for term in hadron.getInfo():
        meta = term[position]
        mom_dis = meta["MomDis"]
        key = mom_dis["MD"] if "MD" in mom_dis else mom_dis["MT"]
        n = 2 if "MD" in mom_dis else 3
        out.append((complex(meta["Factor"]), tuple(int(term[position + (q,)]) for q in range(n)), key))
    return out


# ------------------------------------------------------------- agreement of the engines
@pytest.mark.parametrize("name", list(CORRELATORS))
def test_engines_agree(toy, wick, name):
    path = wick_path(wick, name)
    ops = operators_for(name, np.random.default_rng([4, len(name)]))
    hadrons = [o.hadron() for o in ops]
    for t0, t in [(0, 2), (3, 3)]:
        stacked = run_correlator(toy, path, hadrons, t, t0, engine="stacked")
        assert_close(run_correlator(toy, path, hadrons, t, t0, engine="factorized"), stacked, rtol=1e-12)


def test_operator_with_unequal_numbers_of_displacements(toy, wick):
    """Terms with different displacements in unequal numbers (cannot be stacked by the
    stacked engine, see ``test_known_issues.py``)."""
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    sink = ToyOperator((1, 0), [Term(1.0, (1, 3), (0, 1, 0)), Term(0.5, (2, 4), (0, 1, 0)), Term(0.3, (1, 1))])
    source = ToyOperator((0, 0), [Term(1.0, (3, 1)), Term(0.2j, (4, 2), (0, -1, 0))])
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in (sink, source)}, toy,
                        {1: 2, 0: 0})
    assert_close(run_correlator(toy, path, [sink.hadron(), source.hadron()], 2, 0, engine="factorized"), expected)


# ------------------------------------------------------------------- three hadrons
THREE_HADRONS = {
    "pi+pi+pi+": (lambda: Pion(1) * Pion(1) * Pion(1), [M, M, M]),
    "K+pi+pi+": (lambda: Kaon(1 / 2) * Pion(1) * Pion(1), [M, M, M]),
    "pi+pi+p": (lambda: Pion(1) * Pion(1) * Nucleon(1 / 2), [M, M, B]),
}


def toy_operator(rng, position, kind):
    momentum = [(0, 0, 0), (0, 0, 1), (0, 0, -1), (1, 0, 0)][int(rng.integers(4))]
    if kind == B:
        return ToyOperator(position, random_terms(rng, 2, 3), momentum, baryon=True)
    return ToyOperator(position, random_terms(rng, int(rng.integers(1, 3)), 2), momentum)


@pytest.mark.parametrize("name", list(THREE_HADRONS))
def test_three_hadrons_against_reference(toy, wick, name):
    state, kinds = THREE_HADRONS[name]
    path = wick(name, (1, state()), (0, bar(state())))
    rng = np.random.default_rng(len(name))
    ops = [toy_operator(rng, (1, i), k) for i, k in enumerate(kinds)] + \
          [toy_operator(rng, (0, i), k) for i, k in enumerate(kinds)]
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, {1: 3, 0: 1})
    hadrons = [o.hadron() for o in ops]
    assert_close(run_correlator(toy, path, hadrons, 3, 1, engine="factorized"), expected)
    assert_close(run_correlator(toy, path, hadrons, 3, 1, engine="stacked"), expected)


MOMENTA_3PI = [(0, 0, 1), (0, 0, -1), (0, 0, 0)]


@pytest.fixture
def three_pion_operators(tmp_path):
    """Sink and source three-pion operators read from operator files: three terms (the
    momenta (0,0,1), (0,0,-1), (0,0,0) distributed over the pions), single pions with
    one or two spin terms."""
    single = str(tmp_path / "meson_operators.h5")
    entries = {}
    rng = np.random.default_rng(11)
    for p, path in [((0, 0, 1), "mom_ray_00+"), ((0, 0, -1), "mom_ray_00-"), ((0, 0, 0), "mom_ray_000")]:
        n = 1 if p == (0, 0, 0) else 2
        structures = [[1, 3, 0, 0, 0], [2, 4, 0, 0, 0]][:n]
        entries[("meson_operators", "isovector_du", path, "A2m_1", "SS_0")] = (
            rng.normal(size=n) + 1j * rng.normal(size=n), structures)
    write_single_info(single, entries)
    three = str(tmp_path / "meson_meson_meson_operators.h5")
    rows = []
    for perm in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        row = []
        for k in perm:
            row += list(MOMENTA_3PI[k]) + [0, 1]
        rows.append(row)
    coefficients = rng.normal(size=3) + 1j * rng.normal(size=3)
    write_multi_info(three, "/meson_meson_meson_operators/mom_ray_000/A1_1/S=0_00+_A2m_00-_A2m_000_A2m_0",
                     coefficients, rows)

    def operator(time_slice):
        pions = [Hadron(File_Info_Path=single, Hadron_Type="meson_operators", Hadron_Position=(time_slice, i),
                        Flavor="isovector_du", Momentum=MOMENTA_3PI[i], LGIrrep="A2m", Displacement="SS_0")
                 for i in range(3)]
        return quiet(ThreeHadron, File_Info_Path=three, Total_Momentum=(0, 0, 0), LGIrrep="A1_1", Hadron1=pions[0],
                     Hadron2=pions[1], Hadron3=pions[2], OpNum=0, strangeness=0)

    return operator


def test_three_hadron_operators_against_reference(toy, wick, three_pion_operators):
    path = wick("pi+pi+pi+", (1, Pion(1) * Pion(1) * Pion(1)), (0, bar(Pion(1) * Pion(1) * Pion(1))))
    sink, source = three_pion_operators(1), three_pion_operators(0)
    products = PyCorrTorch(SinkTime=2, SourceTime=0, Hadrons=[sink, source], Path_Wicktract=path).Hadrons_Map
    assert len(products) == 9
    diagrams = read_diagrams(path)
    expected = sum(c["Factor"] * evaluate(diagrams, {h.getHadron_Position(): reference_terms(h) for h in c["Hadrons"]},
                                          toy, {1: 2, 0: 0}) for c in products.values())
    got = correlator(toy, path, [sink, source], 2, 0)
    assert_close(got, expected)
    stats = dict(factorized.last_stats)
    assert stats["terms"] == 9 and stats["cluster_evaluations"] < stats["cluster_instances"]
    assert_close(correlator(toy, path, [sink, source], 2, 0, engine="stacked"), expected)


def test_reuse_of_clusters_does_not_change_the_result(toy, wick, three_pion_operators, monkeypatch):
    path = wick("pi+pi+pi+", (1, Pion(1) * Pion(1) * Pion(1)), (0, bar(Pion(1) * Pion(1) * Pion(1))))
    hadrons = [three_pion_operators(1), three_pion_operators(0)]
    reused = correlator(toy, path, hadrons, 3, 1)
    evaluations = factorized.last_stats["cluster_evaluations"]
    monkeypatch.setattr(factorized, "_REUSE_CLUSTERS", False)
    separate = correlator(toy, path, hadrons, 3, 1)
    assert factorized.last_stats["cluster_evaluations"] == factorized.last_stats["cluster_instances"] > evaluations
    assert_close(reused, separate, rtol=1e-13)


def test_relabelled_hadrons_give_the_same_correlator(toy, wick):
    """Exchanging the positions of the two hadrons on each time slice gives the same correlator."""
    op = twoHO(rep=(1, 1), I=2, I3=2, A=Pion, B=Pion)
    path = wick("pipi_I2", (1, op), (0, bar(op)))
    rng = np.random.default_rng(2)
    terms = [random_terms(rng, 2, 2) for _ in range(4)]
    ops = [ToyOperator((1, 0), terms[0], (0, 0, 1)), ToyOperator((1, 1), terms[1], (0, 0, -1)),
           ToyOperator((0, 0), terms[2], (0, 0, 1)), ToyOperator((0, 1), terms[3], (0, 0, -1))]
    swapped = [ToyOperator((1, 1), terms[0], (0, 0, 1)), ToyOperator((1, 0), terms[1], (0, 0, -1)),
               ToyOperator((0, 1), terms[2], (0, 0, 1)), ToyOperator((0, 0), terms[3], (0, 0, -1))]
    a = run_correlator(toy, path, [o.hadron() for o in ops], 2, 1, engine="factorized")
    b = run_correlator(toy, path, [o.hadron() for o in swapped], 2, 1, engine="factorized")
    assert_close(a, b, rtol=1e-13)


# ------------------------------------------------------------- batched time slices
@pytest.mark.parametrize("engine", ["factorized", "stacked"])
@pytest.mark.parametrize("name", ["pi+", "pi0", "pipi_I1", "proton", "Npi_I3/2", "eta-KKbar"])
def test_sequence_of_sink_times(toy, wick, name, engine):
    path = wick_path(wick, name)
    hadrons = [o.hadron() for o in operators_for(name, np.random.default_rng(6))]
    single = np.array([run_correlator(toy, path, hadrons, t, 1, engine=engine) for t in range(4)])
    options = [{}, {"max_batch": 1}, {"max_batch": 3}] if engine == "factorized" else [{}]
    for opts in options:
        values = run_correlator(toy, path, hadrons, list(range(4)), 1, engine=engine, **opts)
        assert isinstance(values, np.ndarray) and values.shape == (4,) and values.dtype == np.complex128
        np.testing.assert_allclose(values, single, rtol=1e-12, atol=0)
    assert run_correlator(toy, path, hadrons, np.array([2]), 1, engine=engine).shape == (1,)


@pytest.mark.parametrize("engine", ["factorized", "stacked"])
def test_sequences_with_a_current(toy, wick, engine):
    path = wick("pi__J_pi0__pi", (1, Pion(1)), (2, Pion(0)), (0, bar(Pion(1))))
    rng = np.random.default_rng(12)
    ops = [ToyOperator((1, 0), random_terms(rng, 2, 2)), ToyOperator((2, 0), random_terms(rng, 2, 2), (0, 0, 1)),
           ToyOperator((0, 0), random_terms(rng, 2, 2))]
    hadrons = [o.hadron() for o in ops]
    for t0 in (0, 2):
        over_current = run_correlator(toy, path, hadrons, 3, t0, range(4), engine=engine)
        over_sink = run_correlator(toy, path, hadrons, range(4), t0, 1, engine=engine)
        for t in range(4):
            expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy,
                                {1: 3, 2: t, 0: t0}, current_momenta={(2, 0): (0, 0, 1)})
            assert_close(over_current[t], expected)
            expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy,
                                {1: t, 2: 1, 0: t0}, current_momenta={(2, 0): (0, 0, 1)})
            assert_close(over_sink[t], expected)


def test_sequence_of_current_times_without_sink(toy, wick):
    path = wick("J_pi__pi", (2, Pion(1)), (0, bar(Pion(1))))
    rng = np.random.default_rng(13)
    hadrons = [ToyOperator((2, 0), random_terms(rng, 2, 2), (1, 0, 0)).hadron(), ToyOperator((0, 0), random_terms(rng, 1, 2)).hadron()]
    single = [run_correlator(toy, path, hadrons, None, 1, t, engine="factorized") for t in range(4)]
    np.testing.assert_allclose(run_correlator(toy, path, hadrons, None, 1, list(range(4)), engine="factorized",
                                              max_batch=2), single, rtol=1e-12, atol=0)


@pytest.mark.parametrize("engine", ["factorized", "stacked"])
def test_invalid_time_slices(toy, wick, engine):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    hadrons = [ToyOperator((1, 0), [Term(1.0, (1, 3))]).hadron(), ToyOperator((0, 0), [Term(1.0, (3, 1))]).hadron()]
    with pytest.raises(ValueError, match="Only one"):
        run_correlator(toy, path, hadrons, [1, 2], 0, [0, 1], engine=engine)
    with pytest.raises(ValueError, match="SourceTime"):
        run_correlator(toy, path, hadrons, 1, [0, 1], engine=engine)
    with pytest.raises(ValueError, match="empty"):
        run_correlator(toy, path, hadrons, [], 0, engine=engine)
    with pytest.raises(TypeError, match="integer"):
        run_correlator(toy, path, hadrons, 1.5, 0, engine=engine)
    if engine == "factorized":
        with pytest.raises(ValueError, match="max_batch"):
            run_correlator(toy, path, hadrons, [1, 2], 0, engine=engine, max_batch=0)


# --------------------------------------------------------------- caches and data
def test_plan_and_operator_terms_are_reused(toy, wick):
    path = wick("pipi_I1", (1, twoHO(rep=(1, 1), I=1, I3=1, A=Pion, B=Pion)),
                (0, bar(twoHO(rep=(1, 1), I=1, I3=1, A=Pion, B=Pion))))
    ops = operators_for("pipi_I1", np.random.default_rng(1))
    for t0, t in [(0, 1), (1, 2), (2, 3)]:
        run_correlator(toy, path, [o.hadron() for o in ops], t, t0, engine="factorized")
    info = pytortractor.cache_info()
    assert info["plans"]["entries"] == 1 and info["plans"]["misses"] == 1 and info["plans"]["hits"] == 2
    assert info["operator_terms"]["entries"] == len(ops) and info["operator_terms"]["hits"] == 2 * len(ops)
    assert info["factorized_paths"]["entries"] > 0
    pytortractor.clear_caches()
    info = pytortractor.cache_info()
    assert info["plans"]["entries"] == info["operator_terms"]["entries"] == info["factorized_paths"]["entries"] == 0


def test_rewritten_operator_file_is_read_again(toy, wick, tmp_path):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    info_file = str(tmp_path / "meson_operators.h5")

    def write(coefficient):
        if os.path.exists(info_file):
            os.remove(info_file)
        write_single_info(info_file, {("meson_operators", "isovector_du", "mom_ray_000", "A1um_1", "SS_0"):
                                      (np.array([coefficient, 0.5]), [[1, 3, 0, 0, 0], [2, 4, 0, 0, 0]])})

    def value():
        hadrons = [Hadron(File_Info_Path=info_file, Hadron_Type="meson_operators", Hadron_Position=(t, 0),
                          Flavor="isovector_du", Momentum=(0, 0, 0), LGIrrep="A1um_1", Displacement="SS_0")
                   for t in (1, 0)]
        expected = evaluate(read_diagrams(path), {h.getHadron_Position(): reference_terms(h) for h in hadrons}, toy,
                            {1: 2, 0: 0})
        return run_correlator(toy, path, hadrons, 2, 0, engine="factorized"), expected

    write(1.0)
    first, expected = value()
    assert_close(first, expected)
    write(2.0 - 1.0j)
    stat = os.stat(info_file)
    os.utime(info_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    second, expected = value()
    assert first != second
    assert_close(second, expected)


def test_tensors_built_from_data_do_not_outlive_an_evaluation(toy, wick, tmp_path):
    """The same operators with other perambulators and modes give the other correlator."""
    other = ToyData(str(tmp_path), seed=99).load()
    path = wick("pipi_I1", (1, twoHO(rep=(1, 1), I=1, I3=1, A=Pion, B=Pion)),
                (0, bar(twoHO(rep=(1, 1), I=1, I3=1, A=Pion, B=Pion))))
    ops = operators_for("pipi_I1", np.random.default_rng(2))
    hadrons = [o.hadron() for o in ops]
    for data in (toy, other, toy):
        expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, data, {1: 2, 0: 1})
        assert_close(run_correlator(data, path, hadrons, 2, 1, engine="factorized"), expected)


def test_diagrams_with_zero_factor_are_skipped(toy, wick, tmp_path):
    import h5py
    import shutil

    source = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    path = str(tmp_path / "zero.h5")
    shutil.copy(source, path)
    with h5py.File(path, "r+") as f:
        f["Results"]["Diagram_0"]["Factor"][()] = 0.0
    hadrons = [ToyOperator((1, 0), [Term(1.0, (1, 3))]).hadron(), ToyOperator((0, 0), [Term(1.0, (3, 1))]).hadron()]
    assert run_correlator(toy, path, hadrons, 2, 0, engine="factorized") == 0
    assert run_correlator(toy, path, hadrons, [1, 2], 0, engine="factorized").tolist() == [0, 0]


def test_missing_input_is_reported(toy, wick):
    path = wick("K", (1, Kaon(1 / 2)), (0, bar(Kaon(1 / 2))))
    hadrons = [ToyOperator((1, 0), [Term(1.0, (1, 3))]).hadron(), ToyOperator((0, 0), [Term(1.0, (3, 1))]).hadron()]
    c = PyCorrTorch(SinkTime=2, SourceTime=0, Hadrons=hadrons, Path_Wicktract=path, engine="factorized")
    with pytest.raises(ValueError, match="All_Perambulators"):
        c.TorchTractor(All_Perambulators=None, ModeDoublets=toy.loaded_doublets)
    with pytest.raises(ValueError, match="ModeDoublet"):
        c.TorchTractor(All_Perambulators=toy.loaded_perambs)
    with pytest.raises(ValueError, match="Strange"):
        c.TorchTractor(All_Perambulators={"Light": toy.loaded_perambs["Light"], "Strange": None},
                       ModeDoublets=toy.loaded_doublets)
    with pytest.raises(KeyError, match="snkTime7|_t7"):
        quiet(PyCorrTorch(SinkTime=7, SourceTime=0, Hadrons=hadrons, Path_Wicktract=path,
                          engine="factorized").TorchTractor,
              All_Perambulators=toy.loaded_perambs, ModeDoublets=toy.loaded_doublets)
    with pytest.raises(ValueError, match="position"):
        quiet(PyCorrTorch(SinkTime=2, SourceTime=0, Hadrons=[hadrons[0], ToyOperator((0, 1), [Term(1.0, (3, 1))]).hadron()],
                          Path_Wicktract=path, engine="factorized").TorchTractor,
              All_Perambulators=toy.loaded_perambs, ModeDoublets=toy.loaded_doublets)


# ---------------------------------------------------------------------------- options
def test_engine_choice(toy, wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    hadrons = [ToyOperator((1, 0), [Term(1.0, (1, 3))]).hadron(), ToyOperator((0, 0), [Term(1.0, (3, 1))]).hadron()]
    with pytest.raises(ValueError, match="Unknown contraction engine"):
        PyCorrTorch(SinkTime=2, SourceTime=0, Hadrons=hadrons, Path_Wicktract=path, engine="magic")
    with pytest.raises(ValueError):
        pytortractor.set_default_engine("magic")
    old = pytortractor.get_default_engine()
    try:
        pytortractor.set_default_engine("stacked")
        run_correlator(toy, path, hadrons, 2, 0)
        assert pytortractor.cache_info()["setups"]["entries"] == 1
        pytortractor.set_default_engine("factorized")
        run_correlator(toy, path, hadrons, 2, 0)
        assert pytortractor.cache_info()["plans"]["entries"] == 1
    finally:
        pytortractor.set_default_engine(old)
    with pytest.raises(TypeError, match="engine='factorized'"):
        run_correlator(toy, path, hadrons, 2, 0, engine="stacked", max_batch=2)
    with pytest.raises(TypeError, match="Unknown option"):
        run_correlator(toy, path, hadrons, 2, 0, engine="factorized", chunk=2)
    with pytest.raises(TypeError, match="Unknown option"):
        run_correlator(toy, path, hadrons, 2, 0, engine="stacked", chunk=2)
    # options at their default values change nothing, also for the stacked engine
    assert run_correlator(toy, path, hadrons, 2, 0, engine="stacked", max_batch=None, memory_limit=None,
                          share_intermediates=False, compute_dtype=None) == \
        run_correlator(toy, path, hadrons, 2, 0, engine="stacked")


def test_engine_names(monkeypatch):
    """Engine names are case-insensitive; a wrong PYTORTRACTOR_ENGINE warns instead of
    making the package unimportable."""
    from pytortractor.contraction import settings

    assert settings.resolve_engine("Stacked") == "stacked" and settings.resolve_engine(" FACTORIZED ") == "factorized"
    monkeypatch.setenv("PYTORTRACTOR_ENGINE", "Stacked")
    assert settings._from_environment() == "stacked"
    monkeypatch.setenv("PYTORTRACTOR_ENGINE", "magic")
    with pytest.warns(UserWarning, match="PYTORTRACTOR_ENGINE"):
        assert settings._from_environment() == "factorized"
    monkeypatch.delenv("PYTORTRACTOR_ENGINE")
    assert settings._from_environment() == "factorized"


@pytest.mark.parametrize("engine", ["factorized", "stacked"])
def test_time_slices_given_as_strings(toy, wick, engine):
    """Strings of integers are accepted as time slices, as in version 2.0."""
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    hadrons = [ToyOperator((1, 0), [Term(1.0, (1, 3)), Term(0.5j, (2, 4))]).hadron(),
               ToyOperator((0, 0), [Term(1.0, (3, 1))]).hadron()]
    assert run_correlator(toy, path, hadrons, "2", "0", engine=engine) == run_correlator(toy, path, hadrons, 2, 0,
                                                                                          engine=engine)
    np.testing.assert_array_equal(run_correlator(toy, path, hadrons, ["1", "2"], 0, engine=engine),
                                  run_correlator(toy, path, hadrons, [1, 2], 0, engine=engine))
    with pytest.raises(TypeError, match="integer"):
        run_correlator(toy, path, hadrons, "two", 0, engine=engine)


def test_shared_intermediates(toy, wick):
    path = wick_path(wick, "pipi_I0")
    hadrons = [o.hadron() for o in operators_for("pipi_I0", np.random.default_rng(3))]
    plain = run_correlator(toy, path, hadrons, [1, 2, 3], 0, engine="factorized")
    shared = run_correlator(toy, path, hadrons, [1, 2, 3], 0, engine="factorized", share_intermediates=True)
    np.testing.assert_allclose(shared, plain, rtol=1e-13, atol=0)


def test_single_precision(toy, wick):
    path = wick_path(wick, "pipi_I1")
    hadrons = [o.hadron() for o in operators_for("pipi_I1", np.random.default_rng(4))]
    double = run_correlator(toy, path, hadrons, 2, 1, engine="factorized")
    perambs = {fl: quiet(PyTor_Perambulator, Path_Perambulator=toy.paths[f"peram_{fl}"], Device="cpu", cplx128=False)
               for fl in ("Light", "Strange")}
    perambs["Charm"] = None
    doublets = quiet(PyTor_MDoublet, Path_ModeDoublet=toy.paths["doublets"], Device="cpu", cplx128=False)
    c = PyCorrTorch(SinkTime=2, SourceTime=1, Hadrons=hadrons, Path_Wicktract=path, engine="factorized")
    single = quiet(c.TorchTractor, All_Perambulators=perambs, ModeDoublets=doublets)
    upcast = quiet(c.TorchTractor, All_Perambulators=perambs, ModeDoublets=doublets, compute_dtype=torch.complex128)
    downcast = run_correlator(toy, path, hadrons, 2, 1, engine="factorized", compute_dtype=torch.complex64)
    for value in (single, upcast, downcast):
        assert value != double
        assert_close(value, double, rtol=1e-5)


def test_default_precision_is_complex128(toy, wick):
    """complex128 unless complex64 is asked for explicitly (loaders, device choice, contraction)."""
    import inspect

    from pytortractor import PyTor_MTriplet, PyTor_SG_Perambulator, get_best_device
    from pytortractor.loaders.modes import PyTor_MTriplet_Compressed, PyTor_MTriplet_Full

    for loader in (PyTor_Perambulator, PyTor_SG_Perambulator, PyTor_MDoublet, PyTor_MTriplet,
                   PyTor_MTriplet_Full, PyTor_MTriplet_Compressed, get_best_device):
        assert inspect.signature(loader).parameters["cplx128"].default is True, loader.__name__
    assert all(t.dtype == torch.complex128 for t in toy.loaded_perambs["Light"].values())
    assert all(t.dtype == torch.complex128 for t in toy.loaded_doublets.values())
    path = wick_path(wick, "pipi_I1")
    hadrons = [o.hadron() for o in operators_for("pipi_I1", np.random.default_rng(4))]
    value = run_correlator(toy, path, hadrons, 2, 1, engine="factorized")
    assert isinstance(value, complex) and factorized.last_stats["dtype"] == torch.complex128
    values = run_correlator(toy, path, hadrons, [1, 2], 1, engine="factorized")
    assert values.dtype == np.complex128 and factorized.last_stats["dtype"] == torch.complex128
    with pytest.raises(TypeError, match="compute_dtype"):
        run_correlator(toy, path, hadrons, 2, 1, engine="factorized", compute_dtype=torch.float64)


def test_mixed_precision_is_contracted_in_double_precision(toy, wick):
    """complex128 perambulators with complex64 modes: contracted in complex128."""
    path = wick_path(wick, "pipi_I1")
    hadrons = [o.hadron() for o in operators_for("pipi_I1", np.random.default_rng(4))]
    double = run_correlator(toy, path, hadrons, 2, 1, engine="factorized")
    doublets = quiet(PyTor_MDoublet, Path_ModeDoublet=toy.paths["doublets"], Device="cpu", cplx128=False)
    c = PyCorrTorch(SinkTime=2, SourceTime=1, Hadrons=hadrons, Path_Wicktract=path, engine="factorized")
    mixed = quiet(c.TorchTractor, All_Perambulators=toy.loaded_perambs, ModeDoublets=doublets)
    assert factorized.last_stats["dtype"] == torch.complex128
    assert_close(mixed, double, rtol=1e-5)


# ---------------------------------------------------------------------- out of memory
def oom_correlator(toy, wick):
    path = wick_path(wick, "pipi_I1")
    hadrons = [o.hadron() for o in operators_for("pipi_I1", np.random.default_rng(5))]
    return path, hadrons


def test_out_of_memory_halves_the_batch(toy, wick, monkeypatch):
    path, hadrons = oom_correlator(toy, wick)
    expected = [run_correlator(toy, path, hadrons, t, 0, engine="factorized") for t in range(4)]
    real = factorized._execute

    def no_batches(expression, operands):
        inputs, output = expression.split("->")
        if output:
            for subscript, tensor in zip(inputs.split(","), operands):
                if output[0] in subscript and tensor.shape[subscript.index(output[0])] > 1:
                    raise torch.cuda.OutOfMemoryError("simulated")
        return real(expression, operands)

    monkeypatch.setattr(factorized, "_execute", no_batches)
    values = run_correlator(toy, path, hadrons, list(range(4)), 0, engine="factorized")
    assert factorized.last_stats["chunk"] == 1 and factorized.last_stats["chunks"] == 4
    np.testing.assert_allclose(values, expected, rtol=1e-12, atol=0)


def test_out_of_memory_slices_a_contraction(toy, wick, monkeypatch):
    path, hadrons = oom_correlator(toy, wick)
    expected = run_correlator(toy, path, hadrons, 2, 0, engine="factorized")
    real = factorized._execute
    failures = []

    def small_only(expression, operands):
        inputs, output = expression.split("->")
        for subscript, tensor in zip(inputs.split(","), operands):
            if any(letter not in output and size > 2 for letter, size in zip(subscript, tensor.shape)):
                failures.append(expression)
                raise RuntimeError("CUDA out of memory (simulated)")
        return real(expression, operands)

    monkeypatch.setattr(factorized, "_execute", small_only)
    assert_close(run_correlator(toy, path, hadrons, 2, 0, engine="factorized"), expected, rtol=1e-13)
    assert failures


def test_out_of_memory_gives_up_eventually(toy, wick, monkeypatch):
    path, hadrons = oom_correlator(toy, wick)

    def failing(expression, operands):
        raise MemoryError("simulated")

    monkeypatch.setattr(factorized, "_execute", failing)
    with pytest.raises(RuntimeError, match="minimal operations"):
        run_correlator(toy, path, hadrons, 2, 0, engine="factorized")


def test_other_errors_are_not_mistaken_for_out_of_memory(toy, wick, monkeypatch):
    path, hadrons = oom_correlator(toy, wick)

    def broken(expression, operands):
        raise RuntimeError("einsum(): operands do not broadcast")

    monkeypatch.setattr(factorized, "_execute", broken)
    with pytest.raises(RuntimeError, match="broadcast"):
        run_correlator(toy, path, hadrons, [1, 2], 0, engine="factorized")
    assert factorized.is_out_of_memory(torch.cuda.OutOfMemoryError("x"))
    assert factorized.is_out_of_memory(RuntimeError("DefaultCPUAllocator: can't allocate memory"))
    assert not factorized.is_out_of_memory(ValueError("out of memory"))


# --------------------------------------------------------------------------- logging
def test_status_messages_only_when_verbose(toy, wick, capsys):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    hadrons = [ToyOperator((1, 0), [Term(1.0, (1, 3))]).hadron(), ToyOperator((0, 0), [Term(1.0, (3, 1))]).hadron()]
    c = PyCorrTorch(SinkTime=2, SourceTime=0, Hadrons=hadrons, Path_Wicktract=path)
    c.TorchTractor(All_Perambulators=toy.loaded_perambs, ModeDoublets=toy.loaded_doublets)
    assert "Correlator Done" not in capsys.readouterr().out
    try:
        pytortractor.set_verbose()
        c.TorchTractor(All_Perambulators=toy.loaded_perambs, ModeDoublets=toy.loaded_doublets)
        assert "One Complete Correlator Done" in capsys.readouterr().out
    finally:
        pytortractor.set_verbose(False)
    c.TorchTractor(All_Perambulators=toy.loaded_perambs, ModeDoublets=toy.loaded_doublets)
    assert "Correlator Done" not in capsys.readouterr().out


def test_wick_contraction_is_silent_unless_verbose(capsys):
    from pytortractor import OpTimeSlice

    def contract():
        return (OpTimeSlice(1, Pion(1)) * OpTimeSlice(0, bar(Pion(1)))).Laudtracto()

    assert len(contract()) == 1
    assert capsys.readouterr().out == ""
    try:
        pytortractor.set_verbose()
        contract()
        assert "In total, for this correlator there are 1 diagrams" in capsys.readouterr().out
    finally:
        pytortractor.set_verbose(False)


# ------------------------------------------------------- forms of the hadron tensors
FORM_RULES = {
    "term": lambda j, s: "term",
    "spin": lambda j, s: "spin",
    "mixed": lambda j, s: "term" if j % 2 == 0 else "spin",
}


@pytest.fixture
def forced_forms(monkeypatch):
    """``force(rule)`` makes the engine use the given form for every hadron instead of the
    cheapest one, so that every form is tested whatever the cost estimate prefers."""

    def force(rule):
        def choose(plan, number, signature, dims, kind):
            return tuple("J" if s[0] == "J" else FORM_RULES[rule](j, s) for j, s in enumerate(signature))

        monkeypatch.setattr(factorized, "_choose_forms", choose)
        pytortractor.clear_caches()

    return force


@pytest.mark.parametrize("rule", list(FORM_RULES))
@pytest.mark.parametrize("name", ["pi0", "eta-phi", "proton", "Lambda", "Npi_I3/2", "pipi_I0", "Lambda-KbarN"])
def test_every_form_against_the_stacked_engine(toy, wick, forced_forms, name, rule):
    path = wick_path(wick, name)
    hadrons = [o.hadron() for o in operators_for(name, np.random.default_rng([8, len(name)]))]
    expected = [run_correlator(toy, path, hadrons, t, t0, engine="stacked") for t0, t in [(1, 3), (2, 2)]]
    forced_forms(rule)
    for (t0, t), value in zip([(1, 3), (2, 2)], expected):
        assert_close(run_correlator(toy, path, hadrons, t, t0, engine="factorized"), value, rtol=1e-12)
    np.testing.assert_allclose(run_correlator(toy, path, hadrons, [3, 0, 2], 1, engine="factorized"),
                               [run_correlator(toy, path, hadrons, t, 1, engine="stacked") for t in (3, 0, 2)],
                               rtol=1e-12, atol=0)


@pytest.mark.parametrize("rule", list(FORM_RULES))
def test_every_form_with_currents(toy, wick, forced_forms, rule):
    path = wick("pi__J_pi0__pi", (1, Pion(1)), (2, Pion(0)), (0, bar(Pion(1))))
    rng = np.random.default_rng(21)
    ops = [ToyOperator((1, 0), random_terms(rng, 3, 2)), ToyOperator((2, 0), random_terms(rng, 2, 2), (0, 0, 1)),
           ToyOperator((0, 0), random_terms(rng, 2, 2), (1, 0, 0))]
    forced_forms(rule)
    for times in ({1: 3, 2: 1, 0: 0}, {1: 2, 2: 2, 0: 2}):
        expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, times,
                            current_momenta={(2, 0): (0, 0, 1)})
        got = run_correlator(toy, path, [o.hadron() for o in ops], times[1], times[0], times[2], engine="factorized")
        assert_close(got, expected)
    values = run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, [0, 3], engine="factorized")
    for value, tj in zip(values, (0, 3)):
        expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy,
                            {1: 2, 2: tj, 0: 0}, current_momenta={(2, 0): (0, 0, 1)})
        assert_close(value, expected)


@pytest.mark.parametrize("rule", list(FORM_RULES))
@pytest.mark.parametrize("name", list(THREE_HADRONS))
def test_every_form_with_three_hadrons(toy, wick, forced_forms, name, rule):
    state, kinds = THREE_HADRONS[name]
    path = wick(name, (1, state()), (0, bar(state())))
    rng = np.random.default_rng([len(name), 3])
    ops = [toy_operator(rng, (1, i), k) for i, k in enumerate(kinds)] + \
          [toy_operator(rng, (0, i), k) for i, k in enumerate(kinds)]
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, {1: 2, 0: 0})
    forced_forms(rule)
    assert_close(run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, engine="factorized"), expected)


@pytest.mark.parametrize("rule", ["auto"] + list(FORM_RULES))
@pytest.mark.parametrize("name", ["pp", "pipi_I1", "pipi-pi", "Kpi_I1/2", "KKbar_I0", "Npi_I3/2", "Lambda-KbarN",
                                  "pi0"])
def test_shared_intermediates_against_the_stacked_engine(toy, wick, forced_forms, name, rule):
    """Tensors shared between clusters (``share_intermediates=True``) must be the same in
    every cluster that uses them."""
    path = wick_path(wick, name)
    hadrons = [o.hadron() for o in operators_for(name, np.random.default_rng([9, len(name)]))]
    expected = [run_correlator(toy, path, hadrons, t, 1, engine="stacked") for t in (2, 3, 0)]
    if rule != "auto":
        forced_forms(rule)
    assert_close(run_correlator(toy, path, hadrons, 2, 1, engine="factorized", share_intermediates=True),
                 expected[0], rtol=1e-12)
    np.testing.assert_allclose(run_correlator(toy, path, hadrons, [2, 3, 0], 1, engine="factorized",
                                              share_intermediates=True), expected, rtol=1e-12, atol=0)


def test_cost_estimate_prefers_spin_form_for_many_spin_terms(toy, wick):
    """With many distinct spin assignments per meson the dense spin form is cheaper."""
    op = twoHO(rep=(1, 1), I=2, I3=2, A=Pion, B=Pion)
    path = wick("pipi_I2", (1, op), (0, bar(op)))
    rng = np.random.default_rng(31)
    ops = [ToyOperator(p, random_terms(rng, 6, 2), m) for p, m in
           [((1, 0), (0, 0, 1)), ((1, 1), (0, 0, -1)), ((0, 0), (0, 0, 1)), ((0, 1), (0, 0, -1))]]
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, {1: 3, 0: 1})
    assert_close(run_correlator(toy, path, [o.hadron() for o in ops], 3, 1, engine="factorized"), expected)
    assert factorized.last_stats["forms"]["dense"] > 0


def test_memory_limit_sets_the_chunk_size(toy, wick):
    path = wick_path(wick, "pipi_I0")
    hadrons = [o.hadron() for o in operators_for("pipi_I0", np.random.default_rng(1))]
    expected = run_correlator(toy, path, hadrons, list(range(4)), 2, engine="stacked")
    chunks = []
    for limit in (None, 1):
        values = run_correlator(toy, path, hadrons, list(range(4)), 2, engine="factorized", memory_limit=limit)
        np.testing.assert_allclose(values, expected, rtol=1e-12, atol=0)
        chunks.append(factorized.last_stats["chunk"])
    assert chunks == [4, 1]
