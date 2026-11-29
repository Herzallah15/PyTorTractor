"""Correlators with a current insertion (sparse-grid perambulators)."""

import numpy as np
import pytest
from helpers import assert_close, run_correlator
from reference import evaluate, read_diagrams
from toy import ToyOperator, random_terms

from pytortractor.wick.hadrons import bar
from pytortractor.wick.states import Kaon, Pion, sigma, twoHO

CURRENT_MOMENTA = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 0, -1)]


def current(rng, momentum):
    return ToyOperator((2, 0), random_terms(rng, int(rng.integers(1, 4)), 2), momentum)


def meson(rng, position, momentum=(0, 0, 0)):
    return ToyOperator(position, random_terms(rng, int(rng.integers(1, 3)), 2), momentum)


def check(toy, path, ops, times, current_momentum):
    expected = evaluate(read_diagrams(path), {o.position: o.reference_terms() for o in ops}, toy, times,
                        current_momenta={(2, 0): current_momentum})
    got = run_correlator(toy, path, [o.hadron() for o in ops], times.get(1), times[0], times[2])
    assert_close(got, expected)


@pytest.mark.parametrize("momentum", CURRENT_MOMENTA)
@pytest.mark.parametrize("t0,tj", [(0, 0), (0, 2), (1, 3), (3, 1)])
def test_current_pion_to_pion(toy, wick, momentum, t0, tj):
    path = wick("J_pi__pi", (2, Pion(1)), (0, bar(Pion(1))))
    rng = np.random.default_rng([t0, tj, *[m + 1 for m in momentum]])
    check(toy, path, [current(rng, momentum), meson(rng, (0, 0), momentum)], {2: tj, 0: t0}, momentum)


@pytest.mark.parametrize("momentum", CURRENT_MOMENTA[:2])
@pytest.mark.parametrize("t0,tj", [(0, 1), (2, 3)])
def test_current_kaon_to_kaon_pion(toy, wick, momentum, t0, tj):
    kpi = twoHO(rep=(1 / 2, 1), I=1 / 2, I3=1 / 2, A=Kaon, B=Pion)
    path = wick("J_K__Kpi", (2, Kaon(1 / 2)), (0, bar(kpi)))
    rng = np.random.default_rng([t0, tj, 5])
    ops = [current(rng, momentum), meson(rng, (0, 0), (0, 0, 1)), meson(rng, (0, 1), (0, 0, -1))]
    check(toy, path, ops, {2: tj, 0: t0}, momentum)


@pytest.mark.parametrize("momentum", CURRENT_MOMENTA)
@pytest.mark.parametrize("t0,tj,t", [(0, 1, 3), (0, 2, 2), (1, 1, 2), (3, 2, 0)])
def test_three_point_function(toy, wick, momentum, t0, tj, t):
    """pi+ (sink) <- pi0-like current <- pi+ (source)."""
    path = wick("pi__J_pi0__pi", (1, Pion(1)), (2, Pion(0)), (0, bar(Pion(1))))
    rng = np.random.default_rng([t0, tj, t, 9])
    ops = [meson(rng, (1, 0)), current(rng, momentum), meson(rng, (0, 0))]
    check(toy, path, ops, {1: t, 2: tj, 0: t0}, momentum)


def test_current_with_quark_loop_is_rejected(toy, wick):
    """A current whose quark and antiquark contract with each other is not supported
    and raises a clear error instead of returning a wrong number."""
    path = wick("pi__J_sigma__pi", (1, Pion(1)), (2, sigma(0)), (0, bar(Pion(1))))
    rng = np.random.default_rng(1)
    ops = [meson(rng, (1, 0)), current(rng, (0, 0, 0)), meson(rng, (0, 0))]
    with pytest.raises(TypeError, match="loop in a current"):
        run_correlator(toy, path, [o.hadron() for o in ops], 2, 0, 1)


def test_current_phase_is_applied(toy, wick):
    """A non-zero current momentum changes the result (the phase is not ignored)."""
    path = wick("J_pi__pi", (2, Pion(1)), (0, bar(Pion(1))))
    rng = np.random.default_rng(4)
    terms = random_terms(rng, 2, 2)
    source = meson(rng, (0, 0))
    values = [run_correlator(toy, path, [ToyOperator((2, 0), terms, p).hadron(), source.hadron()], None, 0, 2)
              for p in [(0, 0, 0), (0, 0, 1)]]
    assert abs(values[0] - values[1]) > 1e-6 * abs(values[0])
