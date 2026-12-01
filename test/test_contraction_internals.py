"""Contraction paths, cluster plans and the out-of-memory fallback of the stacked engine.

The tests that go through ``PyCorrTorch`` use ``engine="stacked"``; the factorized engine
has its own tests in ``test_engine.py``.
"""

import numpy as np
import opt_einsum as oe
import pytest
import torch
from helpers import assert_close, run_correlator
from reference import evaluate, read_diagrams
from toy import ToyOperator, random_terms

from pytortractor.contraction import paths, single
from pytortractor.contraction.helpers import co_to_Hadorn_co, combine_all, hdrn_type, pick_combis
from pytortractor.contraction.paths import NormalizePattern, default_path
from pytortractor.contraction.plan import Perambulator_Mode_Handler, compile_cluster, run_cluster, stacker
from pytortractor.contraction.single import PyCorrTorch_SingleCor
from pytortractor.wick.hadrons import bar
from pytortractor.wick.states import Nucleon, Pion


def test_normalize_pattern():
    assert NormalizePattern("ya", "yzab", "yz") == NormalizePattern("yq", "yzqr", "yz")
    assert NormalizePattern("ya", "yzab", "yz") != NormalizePattern("ya", "yzba", "yz")


def test_default_path_is_the_path_opt_einsum_chooses():
    rng = np.random.default_rng(0)
    ops = [torch.tensor(rng.normal(size=s)) for s in [(3, 4), (4, 5), (5, 6), (6, 3)]]
    expression = "ab,bc,cd,da->"
    assert default_path(expression, ops) == oe.contract_path(expression, *ops)[0]
    assert len(paths.DEFAULT_PATHS) == 1
    default_path(expression, ops)
    assert len(paths.DEFAULT_PATHS) == 1
    np.testing.assert_allclose(oe.contract(expression, *ops, optimize=default_path(expression, ops)),
                               oe.contract(expression, *ops))


def test_helpers():
    assert hdrn_type("meson_operators") == "M" and hdrn_type("baryon_operators") == "B"
    assert co_to_Hadorn_co(((1, 0), (0, 0)), {(1, 0): "a", (0, 0): "b"}) == ["a", "b"]
    assert pick_combis({(0, 0), (1, 0)}, {((1, 0), (0, 0)): "x", ((1, 1),): "y"}) == "x"
    with pytest.raises(ValueError):
        pick_combis({(2, 0)}, {((1, 0),): "x"})
    results = [((None, (0, 2)), torch.tensor(2.0)), ((None, (0,)), torch.tensor(3.0)), ((None, (1,)), torch.tensor(5.0))]
    factors = [np.float64(1.0), np.float64(-1.0), np.float64(0.5)]
    assert combine_all((results, factors)) == 1.0 * 2 * 3 - 1.0 * 5 + 0.5 * 2


def test_stacker():
    rows = [[torch.ones(2), torch.zeros(3)], [2 * torch.ones(2), torch.ones(3)]]
    stacked = stacker(rows)
    assert [s.shape for s in stacked] == [(2, 2), (2, 3)]


def single_correlator(path, ops, t, t0):
    return PyCorrTorch_SingleCor(SinkTime=t, SourceTime=t0, Hadrons=[o.hadron() for o in ops], Path_Wicktract=path)


@pytest.mark.parametrize("name,slices,kinds", [
    ("pion", [(1, Pion(1)), (0, bar(Pion(1)))], [False, False]),
    ("nucleon", [(1, Nucleon(1 / 2)), (0, bar(Nucleon(1 / 2)))], [True, True]),
])
def test_compiled_plan_reused_for_other_time_slices(toy, wick, name, slices, kinds):
    path = wick(name, *slices)
    rng = np.random.default_rng(1)
    ops = [ToyOperator((1, 0), random_terms(rng, 2, 3 if kinds[0] else 2), baryon=kinds[0]),
           ToyOperator((0, 0), random_terms(rng, 2, 3 if kinds[1] else 2), baryon=kinds[1])]
    contractor = single_correlator(path, ops, 1, 0)
    full = contractor.clusters_with_kies[0]
    plan = compile_cluster(Full_Cluster=full[1][1], All_Mode_Info=full[1][0]["MDT_Info"],
                           Mode_Unsplitted_Index=",".join(full[1][0]["Mode_Index_Info"]),
                           Hadron_Momenta=contractor.hadron_momentum_map)
    for t0, t in [(0, 1), (2, 3), (3, 0)]:
        a = run_cluster(plan, snktime=t, srctime=t0, Prmbltr=toy.loaded_perambs, ModeD=toy.loaded_doublets,
                        ModeT=toy.loaded_triplets)
        b = Perambulator_Mode_Handler(Full_Cluster=full[1][1], All_Mode_Info=full[1][0]["MDT_Info"], snktime=t,
                                      srctime=t0, Mode_Unsplitted_Index=",".join(full[1][0]["Mode_Index_Info"]),
                                      Prmbltr=toy.loaded_perambs, ModeD=toy.loaded_doublets,
                                      ModeT=toy.loaded_triplets, Hadron_Momenta=contractor.hadron_momentum_map)
        assert a[0] == b[0] and a[1] == b[1]
        for x, y in zip(a[2] + a[3], b[2] + b[3]):
            assert torch.equal(x, y)


def test_missing_input_is_rejected(toy, wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    ops = [ToyOperator((1, 0), random_terms(np.random.default_rng(0), 1, 2)),
           ToyOperator((0, 0), random_terms(np.random.default_rng(1), 1, 2))]
    contractor = single_correlator(path, ops, 1, 0)
    with pytest.raises(ValueError):
        contractor.TorchTractor_SingleCor(All_Perambulators=None, ModeDoublets=toy.loaded_doublets)
    with pytest.raises(ValueError):
        contractor.TorchTractor_SingleCor(All_Perambulators=toy.loaded_perambs)


# ----------------------------------------------------------------- large contractions
def npi_setup(wick):
    op = Nucleon(1 / 2) * Pion(1)
    path = wick("Npi", (1, op), (0, bar(op)))
    rng = np.random.default_rng(8)
    ops = [ToyOperator((1, 0), random_terms(rng, 2, 3), baryon=True), ToyOperator((1, 1), random_terms(rng, 2, 2)),
           ToyOperator((0, 0), random_terms(rng, 1, 3), baryon=True), ToyOperator((0, 1), random_terms(rng, 2, 2))]
    return path, ops


def test_large_contraction_uses_searched_path(toy, wick):
    path, ops = npi_setup(wick)
    run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, engine="stacked")
    assert len(paths.SEARCHED_PATHS) > 0
    n = len(paths.SEARCHED_PATHS)
    run_correlator(toy, path, [o.hadron() for o in ops], 3, 1, engine="stacked")
    assert len(paths.SEARCHED_PATHS) == n


def test_out_of_memory_falls_back_to_chunks(toy, wick, monkeypatch):
    path, ops = npi_setup(wick)
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, {1: 2, 0: 0})
    real_contract = oe.contract
    calls = {"failed": 0, "chunks": 0}

    def flaky_contract(expression, *operands, **kwargs):
        if "optimize" in kwargs and not isinstance(kwargs["optimize"], str) and len(operands) > 8:
            calls["failed"] += 1
            raise torch.cuda.OutOfMemoryError("simulated")
        if len(operands) > 8:
            calls["chunks"] += 1
        return real_contract(expression, *operands, **kwargs)

    monkeypatch.setattr(single.oe, "contract", flaky_contract)
    got = run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, engine="stacked")
    assert calls["failed"] > 0 and calls["chunks"] > 0
    assert_close(got, expected)


def test_chunks_are_halved_until_they_fit(toy, wick, monkeypatch):
    path, ops = npi_setup(wick)
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, {1: 2, 0: 0})
    real_contract = oe.contract
    sizes = []

    def picky_contract(expression, *operands, **kwargs):
        if len(operands) > 8:
            y, z = operands[-1].shape[0], operands[-1].shape[1]
            sizes.append((y, z))
            if y * z > 1:
                raise RuntimeError("simulated: too large")
        return real_contract(expression, *operands, **kwargs)

    monkeypatch.setattr(single.oe, "contract", picky_contract)
    got = run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, engine="stacked")
    assert (1, 1) in sizes and any(y * z > 1 for y, z in sizes)
    assert_close(got, expected)


def test_chunking_gives_up_eventually(toy, wick, monkeypatch):
    path, ops = npi_setup(wick)
    real_contract = oe.contract

    def failing_contract(expression, *operands, **kwargs):
        if len(operands) > 8:
            raise RuntimeError("simulated: always too large")
        return real_contract(expression, *operands, **kwargs)

    monkeypatch.setattr(single.oe, "contract", failing_contract)
    with pytest.raises(RuntimeError, match="minimal operations"):
        run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, engine="stacked")
