"""``PyCorrTorch`` against the independent reference evaluator for many correlators.

Every correlator is evaluated with random toy operators (random spin structures,
coefficients, momenta and displacements) for several seeds and time pairs.
"""

import numpy as np
import pytest
from helpers import assert_close, run_correlator
from reference import brute_force_diagrams, evaluate, read_diagrams, summed
from toy import MOMENTA, ToyOperator, quiet, random_terms

from pytortractor import merge_hdf5_files
from pytortractor.wick.hadrons import bar
from pytortractor.wick.states import (Delta, Eta, Kaon, KaonC, Lambda, Nucleon, Omega, Phi, Pion, Sigma, Xi,
                                      sigma, twoHO)

M, B = "meson", "baryon"
SEEDS = [11, 22, 33]
TIME_PAIRS = [(0, 2), (1, 3), (3, 1)]


def pipi(I, I3=None):
    return twoHO(rep=(1, 1), I=I, I3=I if I3 is None else I3, A=Pion, B=Pion)


def kpi(I):
    return twoHO(rep=(1 / 2, 1), I=I, I3=1 / 2, A=Kaon, B=Pion)


def kkbar(I):
    return twoHO(rep=(1 / 2, 1 / 2), I=I, I3=0, A=Kaon, B=KaonC)


# name: (sink operator, source operator, kinds of the sink hadrons, kinds of the source hadrons)
CORRELATORS = {
    # one hadron -> one hadron
    "pi+": (Pion(1), Pion(1), [M], [M]),
    "pi-": (Pion(-1), Pion(-1), [M], [M]),
    "pi0": (Pion(0), Pion(0), [M], [M]),
    "eta": (Eta(), Eta(), [M], [M]),
    "phi": (Phi(), Phi(), [M], [M]),
    "sigma": (sigma(0), sigma(0), [M], [M]),
    "eta-phi": (Eta(), Phi(), [M], [M]),
    "eta-sigma": (Eta(), sigma(0), [M], [M]),
    "phi-eta": (Phi(), Eta(), [M], [M]),
    "K": (Kaon(1 / 2), Kaon(1 / 2), [M], [M]),
    "K0": (Kaon(-1 / 2), Kaon(-1 / 2), [M], [M]),
    "Kbar": (KaonC(1 / 2), KaonC(1 / 2), [M], [M]),
    "proton": (Nucleon(1 / 2), Nucleon(1 / 2), [B], [B]),
    "neutron": (Nucleon(-1 / 2), Nucleon(-1 / 2), [B], [B]),
    "Lambda": (Lambda(), Lambda(), [B], [B]),
    "Sigma+": (Sigma(1), Sigma(1), [B], [B]),
    "Sigma0": (Sigma(0), Sigma(0), [B], [B]),
    "Xi": (Xi(1 / 2), Xi(1 / 2), [B], [B]),
    "Omega": (Omega(), Omega(), [B], [B]),
    "Delta++": (Delta(3 / 2), Delta(3 / 2), [B], [B]),
    "Delta+": (Delta(1 / 2), Delta(1 / 2), [B], [B]),
    # one hadron <-> two hadrons
    "eta-KKbar": (Eta(), kkbar(0), [M], [M, M]),
    "phi-KKbar": (Phi(), kkbar(0), [M], [M, M]),
    "KKbar-eta": (kkbar(0), Eta(), [M, M], [M]),
    "pi-pipi": (Pion(1), pipi(1), [M], [M, M]),
    "pipi-pi": (pipi(1), Pion(1), [M, M], [M]),
    "K-Kpi": (Kaon(1 / 2), kpi(1 / 2), [M], [M, M]),
    "Kpi-K": (kpi(1 / 2), Kaon(1 / 2), [M, M], [M]),
    "Lambda-KbarN": (Lambda(), twoHO(rep=(1 / 2, 1 / 2), I=0, I3=0, A=KaonC, B=Nucleon), [B], [M, B]),
    # two hadrons -> two hadrons
    "pipi_I2": (pipi(2), pipi(2), [M, M], [M, M]),
    "pipi_I1": (pipi(1), pipi(1), [M, M], [M, M]),
    "pipi_I0": (pipi(0), pipi(0), [M, M], [M, M]),
    "Kpi_I1/2": (kpi(1 / 2), kpi(1 / 2), [M, M], [M, M]),
    "Kpi_I3/2": (twoHO(rep=(1 / 2, 1), I=3 / 2, I3=3 / 2, A=Kaon, B=Pion),
                 twoHO(rep=(1 / 2, 1), I=3 / 2, I3=3 / 2, A=Kaon, B=Pion), [M, M], [M, M]),
    "KKbar_I0": (kkbar(0), kkbar(0), [M, M], [M, M]),
    "KKbar_I1": (kkbar(1), kkbar(1), [M, M], [M, M]),
    "Npi_I3/2": (Nucleon(1 / 2) * Pion(1), Nucleon(1 / 2) * Pion(1), [B, M], [B, M]),
    "pp": (Nucleon(1 / 2) * Nucleon(1 / 2), Nucleon(1 / 2) * Nucleon(1 / 2), [B, B], [B, B]),
}
MESONIC = [name for name, (_, _, k1, k0) in CORRELATORS.items() if B not in k1 + k0]


def random_operator(rng, position, kind):
    if kind == B:
        momentum = MOMENTA[int(rng.integers(len(MOMENTA)))]
        return ToyOperator(position, random_terms(rng, int(rng.integers(1, 3)), 3), momentum, baryon=True)
    momentum = MOMENTA[int(rng.integers(len(MOMENTA)))]
    if momentum != (0, 0, 0):
        return ToyOperator(position, random_terms(rng, int(rng.integers(1, 4)), 2), momentum)
    # every displacement occurs equally often (see test_known_issues.py for the general case)
    choices = [(0, 0, 0), (0, 1, 0), (0, -1, 0), (0, 2, 0)]
    picked = [choices[i] for i in rng.choice(len(choices), size=int(rng.integers(1, 3)), replace=False)]
    per_displacement = int(rng.integers(1, 3))
    terms = []
    for d in picked:
        terms += random_terms(rng, per_displacement, 2, [d])
    return ToyOperator(position, terms, momentum)


def operators_for(name, rng):
    _, _, sink_kinds, source_kinds = CORRELATORS[name]
    return ([random_operator(rng, (1, i), k) for i, k in enumerate(sink_kinds)]
            + [random_operator(rng, (0, i), k) for i, k in enumerate(source_kinds)])


def wick_path(wick, name):
    sink, source, _, _ = CORRELATORS[name]
    return wick(name.replace("/", "_"), (1, sink), (0, bar(source)))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", list(CORRELATORS))
def test_against_reference(toy, wick, name, seed):
    path = wick_path(wick, name)
    rng = np.random.default_rng([seed, len(name)])
    ops = operators_for(name, rng)
    diagrams = read_diagrams(path)
    for t0, t in TIME_PAIRS[: 2 if name in ("pp", "Npi_I3/2") else 3]:
        expected = evaluate(diagrams, {o.position: o.reference_terms() for o in ops}, toy, {1: t, 0: t0})
        assert_close(run_correlator(toy, path, [o.hadron() for o in ops], t, t0), expected)


@pytest.mark.parametrize("name", MESONIC)
def test_diagram_file_equals_unsimplified_wick(toy, wick, name):
    """For mesons the stored diagrams are exactly the result of Wick's theorem."""
    sink, source, _, _ = CORRELATORS[name]
    path = wick_path(wick, name)
    stored = summed(read_diagrams(path))
    full = summed(brute_force_diagrams((1, sink), (0, bar(source))))
    assert stored.keys() == full.keys()
    for props, factor in full.items():
        assert abs(stored[props] - factor) < 1e-12


@pytest.mark.parametrize("name", ["pi+", "pi0", "K", "eta-KKbar", "pipi_I1", "Kpi_I1/2"])
def test_all_time_pairs(toy, wick, name):
    """Every (t0, t) combination agrees with the reference, and the values differ
    between the pairs (the time slices are really used)."""
    path = wick_path(wick, name)
    ops = operators_for(name, np.random.default_rng(7))
    diagrams = read_diagrams(path)
    values = []
    for t0 in (0, 1, 2, 3):
        for t in (0, 1, 2, 3):
            expected = evaluate(diagrams, {o.position: o.reference_terms() for o in ops}, toy, {1: t, 0: t0})
            got = run_correlator(toy, path, [o.hadron() for o in ops], t, t0)
            assert_close(got, expected)
            values.append(got)
    assert len({round(abs(v), 6) for v in values}) > 1


@pytest.mark.parametrize("name", ["pi+", "proton", "pipi_I2", "eta-KKbar"])
def test_linearity_in_the_operators(toy, wick, name):
    """Correlators are linear in the sink and antilinear in the source coefficients."""
    path = wick_path(wick, name)
    rng = np.random.default_rng(3)
    ops = operators_for(name, rng)
    base = run_correlator(toy, path, [o.hadron() for o in ops], 2, 0)
    scaled = []
    for o in ops:
        factor = 2.0 - 1.5j
        scaled.append(ToyOperator(o.position, o.terms, o.momentum, o.baryon, scale=factor))
    value = run_correlator(toy, path, [o.hadron() for o in scaled], 2, 0)
    n_sink = sum(1 for o in ops if o.position[0] == 1)
    n_source = len(ops) - n_sink
    assert_close(value, base * (2.0 - 1.5j) ** n_sink * np.conj(2.0 - 1.5j) ** n_source)


def test_sub_path_of_merged_file(toy, wick, tmp_path):
    """Correlators read from a group of a merged diagram file."""
    paths = [wick_path(wick, n) for n in ("pi+", "K", "proton")]
    merged = str(tmp_path / "merged.h5")
    quiet(merge_hdf5_files, output_path=merged, input_paths=paths)
    for name, path in zip(("pi+", "K", "proton"), paths):
        ops = operators_for(name, np.random.default_rng(5))
        group = path.split("/")[-1][:-3]
        direct = run_correlator(toy, path, [o.hadron() for o in ops], 2, 1)
        from_group = run_correlator(toy, merged, [o.hadron() for o in ops], 2, 1, sub_path=group)
        assert_close(from_group, direct, rtol=1e-14)
