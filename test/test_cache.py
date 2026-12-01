"""Reuse of clustered diagrams, prepared correlators and contraction paths.

The prepared correlators (``SETUPS``) belong to the stacked engine, so the tests that count
them use ``engine="stacked"``; the caches of the factorized engine are tested in
``test_engine.py``.
"""

import os

import pytest
from helpers import assert_close, run_correlator
from reference import evaluate, read_diagrams
from toy import Term, ToyOperator, write_wick_file

import pytortractor
from pytortractor.contraction import cache, paths
from pytortractor.contraction.cache import LRUCache, file_signature, hadron_signature, setup_key
from pytortractor.wick.hadrons import bar
from pytortractor.wick.states import Eta, Kaon, Pion


def pion_ops(momentum=(0, 0, 0)):
    return [ToyOperator((1, 0), [Term(0.5, (1, 3)), Term(1j, (2, 4))], momentum),
            ToyOperator((0, 0), [Term(1.0, (3, 1))], momentum)]


@pytest.mark.parametrize("engine", ["stacked", "factorized"])
def test_results_identical_with_and_without_caching(toy, wick, engine):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    ops = pion_ops()
    cached = [run_correlator(toy, path, [o.hadron() for o in ops], t, 0, engine=engine) for t in range(4)]
    pytortractor.set_cache_enabled(False)
    uncached = [run_correlator(toy, path, [o.hadron() for o in ops], t, 0, engine=engine) for t in range(4)]
    assert cached == uncached
    info = pytortractor.cache_info()
    assert info["setups"]["entries"] == info["plans"]["entries"] == info["operator_terms"]["entries"] == 0


def test_prepared_correlators_are_reused_across_time_pairs(toy, wick):
    path = wick("eta", (1, Eta()), (0, bar(Eta())))
    ops = pion_ops()
    for t0 in range(4):
        for t in range(4):
            run_correlator(toy, path, [o.hadron() for o in ops], t, t0, engine="stacked")
    info = pytortractor.cache_info()
    assert info["setups"]["entries"] == 1
    assert info["setups"]["misses"] == 1 and info["setups"]["hits"] == 15
    assert info["clusters"]["entries"] == 1 and info["clusters"]["misses"] == 1


def test_equal_operators_built_twice_share_one_entry(toy, wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    run_correlator(toy, path, [o.hadron() for o in pion_ops()], 1, 0, engine="stacked")
    run_correlator(toy, path, [o.hadron() for o in pion_ops()], 2, 0, engine="stacked")
    assert pytortractor.cache_info()["setups"]["entries"] == 1


def test_different_operators_get_different_entries(toy, wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    a = run_correlator(toy, path, [o.hadron() for o in pion_ops()], 1, 0, engine="stacked")
    b = run_correlator(toy, path, [o.hadron() for o in pion_ops((0, 0, 1))], 1, 0, engine="stacked")
    assert a != b
    assert pytortractor.cache_info()["setups"]["entries"] == 2


@pytest.mark.parametrize("engine", ["stacked", "factorized"])
def test_rewritten_diagram_file_is_read_again(toy, tmp_path, engine):
    path = str(tmp_path / "changing.h5")
    write_wick_file(path, (1, Pion(1)), (0, bar(Pion(1))))
    ops = pion_ops()
    first = run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, engine=engine)
    write_wick_file(path, (1, Kaon(1 / 2)), (0, bar(Kaon(1 / 2))))
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    second = run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, engine=engine)
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, {1: 2, 0: 0})
    assert first != second
    assert_close(second, expected)


def test_clear_and_resize():
    caches = (cache.SETUPS, cache.CLUSTERS, cache.PLANS, cache.OPERATOR_TERMS)
    for i, c in enumerate(caches):
        c.put(str(i), i)
    paths.FACTORIZED_PATHS["x"] = 1
    pytortractor.clear_caches()
    assert all(len(c) == 0 for c in caches) and not paths.FACTORIZED_PATHS
    old = tuple(c.maxsize for c in caches)
    try:
        pytortractor.set_cache_size(setups=3, clusters=2, plans=5, operator_terms=7)
        assert tuple(c.maxsize for c in caches) == (3, 2, 5, 7)
    finally:
        pytortractor.set_cache_size(setups=old[0], clusters=old[1], plans=old[2], operator_terms=old[3])


def test_factorized_paths_are_bounded():
    bounded = paths.BoundedDict(maxsize=3)
    for i in range(5):
        bounded[i] = i
    assert list(bounded) == [2, 3, 4] and bounded.get(1) is None and bounded[4] == 4
    assert isinstance(paths.FACTORIZED_PATHS, paths.BoundedDict) and paths.FACTORIZED_PATHS.maxsize > 1000


def test_lru_cache():
    c = LRUCache(maxsize=2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    assert (c.hits, c.misses) == (3, 1)
    c.clear()
    assert len(c) == 0 and (c.hits, c.misses) == (0, 0)


def test_signatures(tmp_path):
    path = tmp_path / "f.h5"
    path.write_bytes(b"x")
    assert file_signature(str(path))[0] == str(path)
    assert file_signature(str(tmp_path / "missing.h5")) is None
    a, b = pion_ops()[0].hadron(), pion_ops()[0].hadron()
    assert hadron_signature(a) == hadron_signature(b)
    assert hadron_signature(a) != hadron_signature(pion_ops((0, 0, 1))[0].hadron())
    assert hadron_signature(a) != hadron_signature(a * 2)


def test_no_caching_for_unidentifiable_input(tmp_path):
    hadrons = [o.hadron() for o in pion_ops()]
    assert setup_key(hadrons, str(tmp_path / "missing.h5"), None) is None
    path = tmp_path / "f.h5"
    path.write_bytes(b"x")
    assert setup_key(hadrons, str(path), None) is not None
    pytortractor.set_cache_enabled(False)
    assert setup_key(hadrons, str(path), None) is None
    assert not cache.cache_enabled()


def test_cache_info_keys():
    assert set(pytortractor.cache_info()) == {"clusters", "setups", "operator_tables", "default_paths",
                                              "searched_paths", "plans", "operator_terms", "factorized_paths"}


def test_lru_eviction_keeps_results_correct(toy, wick):
    path = wick("pion", (1, Pion(1)), (0, bar(Pion(1))))
    old = cache.SETUPS.maxsize
    try:
        pytortractor.set_cache_size(setups=1)
        a, b = pion_ops(), pion_ops((0, 0, 1))
        values = [run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, engine="stacked") for ops in (a, b, a, b)]
        assert values[0] == values[2] and values[1] == values[3]
        assert pytortractor.cache_info()["setups"]["entries"] == 1
    finally:
        pytortractor.set_cache_size(setups=old)
