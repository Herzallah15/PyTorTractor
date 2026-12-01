"""The Wick diagrams in ``Basic_Tests.hdf5`` regenerated with the current package.

``version_1/UnitTests/WD_Unit_Tests.py`` generated the diagram files of the correlators
in ``check_correlators.py`` and merged them into ``Basic_Tests.hdf5`` (one group per
correlator).  Here every group is generated again from the same operators and compared:
same diagrams (perambulator topologies) with the same factors.
"""

from collections import defaultdict

import h5py
import pytest

from regression_support import data_path, quiet, require

FLAVORS = {7: "Light", 8: "Strange", 9: "Charm"}


def operators(name):
    """The operators of every group, as in ``WD_Unit_Tests.py``: ``[(time slice, operator), ...]``."""
    from pytortractor.wick.hadrons import bar
    from pytortractor.wick.states import Eta, Kaon, KaonC, Lambda, Nucleon, Phi, Pion, sigma, twoHO

    kkbar = twoHO(rep=(1 / 2, 1 / 2), I=0, I3=0, A=Kaon, B=KaonC)
    kpi_doublet = twoHO(rep=(1 / 2, 1), I=1 / 2, I3=1 / 2, A=Kaon, B=Pion)
    kpi_quartet = twoHO(rep=(1 / 2, 1), I=3 / 2, I3=3 / 2, A=Kaon, B=Pion)
    pipi_triplet = twoHO(rep=(1, 1), I=1, I3=1, A=Pion, B=Pion)
    kbar_nucleon = twoHO(rep=(1 / 2, 1 / 2), I=0, I3=0, A=KaonC, B=Nucleon)
    table = {
        "Jpion_pion": [(2, Pion(1)), (0, bar(Pion(1)))],
        "Jkaon_isodoublet_kaon_pion": [(2, Kaon(1 / 2)), (0, bar(kpi_doublet))],
        "phi_phi": [(1, Phi()), (0, bar(Phi()))],
        "eta_eta": [(1, Eta()), (0, bar(Eta()))],
        "eta_phi": [(1, Eta()), (0, bar(Phi()))],
        "eta_isosinglet_kaon_kbar": [(1, Eta()), (0, bar(kkbar))],
        "phi_isosinglet_kaon_kbar": [(1, Phi()), (0, bar(kkbar))],
        "isosinglet_kaon_kbar_isosinglet_kaon_kbar": [(1, kkbar), (0, bar(kkbar))],
        "isodoublet_kaon_pion_isodoublet_kaon_pion": [(1, kpi_doublet), (0, bar(kpi_doublet))],
        "isodoublet_kaon_pion_kaon": [(1, kpi_doublet), (0, bar(Kaon(1 / 2)))],
        "kaon_isodoublet_kaon_pion": [(1, Kaon(1 / 2)), (0, bar(kpi_doublet))],
        "pion_isotriplet_pion_pion": [(1, Pion(1)), (0, bar(pipi_triplet))],
        "isoquartet_kaon_pion_isoquartet_kaon_pion": [(1, kpi_quartet), (0, bar(kpi_quartet))],
        "lambda_isosinglet_kbar_nucleon": [(1, Lambda()), (0, bar(kbar_nucleon))],
        "isosinglet_kbar_nucleon_lambda": [(1, kbar_nucleon), (0, bar(Lambda()))],
        "isotriplet_pion_pion_isotriplet_pion_pion": [(1, pipi_triplet), (0, bar(pipi_triplet))],
        "kaon_kaon": [(1, Kaon(1 / 2)), (0, bar(Kaon(1 / 2)))],
        "lambda_lambda": [(1, Lambda(0)), (0, bar(Lambda(0)))],
        "pion_pion": [(1, Pion(1)), (0, bar(Pion(1)))],
        "sigma_sigma": [(1, sigma(0)), (0, bar(sigma(0)))],
        "nucleon_nucleon": [(1, Nucleon(1 / 2)), (0, bar(Nucleon(1 / 2)))],
    }
    return table[name]


GROUPS = [
    "Jpion_pion", "Jkaon_isodoublet_kaon_pion", "phi_phi", "eta_eta", "eta_phi",
    "eta_isosinglet_kaon_kbar", "phi_isosinglet_kaon_kbar", "isosinglet_kaon_kbar_isosinglet_kaon_kbar",
    "isodoublet_kaon_pion_isodoublet_kaon_pion", "isodoublet_kaon_pion_kaon", "kaon_isodoublet_kaon_pion",
    "pion_isotriplet_pion_pion", "isoquartet_kaon_pion_isoquartet_kaon_pion", "lambda_isosinglet_kbar_nucleon",
    "isosinglet_kbar_nucleon_lambda", "isotriplet_pion_pion_isotriplet_pion_pion", "kaon_kaon",
    "lambda_lambda", "pion_pion", "sigma_sigma", "nucleon_nucleon",
]


def read_diagrams(group):
    """``{frozenset of (quark, antiquark, flavor): summed factor}`` of one diagram group."""
    results = group["Results"]
    diagrams = defaultdict(complex)
    for i in range(int(results.attrs["number_of_diagrams"])):
        diagram = results[f"Diagram_{i}"]
        topology = frozenset(
            (tuple(int(x) for x in q), tuple(int(x) for x in qb), FLAVORS[int(flavor[0])])
            for q, qb, flavor in diagram["Topology"][:]
        )
        diagrams[topology] += complex(diagram["Factor"][()])
    return {topology: factor for topology, factor in diagrams.items() if abs(factor) > 1e-12}


def test_every_group_is_covered():
    require("Basic_Tests.hdf5")
    with h5py.File(data_path("Basic_Tests.hdf5"), "r") as f:
        assert sorted(f.keys()) == sorted(GROUPS)


@pytest.mark.parametrize("name", GROUPS)
def test_diagrams_are_reproduced(name, tmp_path):
    require("Basic_Tests.hdf5")
    from pytortractor.wick.contraction import OpTimeSlice
    from pytortractor.wick.io import writeresults

    slices = [OpTimeSlice(t, op) for t, op in operators(name)]

    def generate():
        product = slices[0] * slices[1]
        writeresults(product.Laudtracto(), *slices, path=str(tmp_path / "diagrams.hdf5"))

    quiet(generate)
    with h5py.File(tmp_path / "diagrams.hdf5", "r") as new, h5py.File(data_path("Basic_Tests.hdf5"), "r") as old:
        generated, stored = read_diagrams(new), read_diagrams(old[name])
    assert set(generated) == set(stored), f"{name}: the diagrams differ"
    for topology, factor in stored.items():
        assert abs(generated[topology] - factor) <= 1e-12 * max(1.0, abs(factor)), (
            f"{name}: factor {generated[topology]} instead of {factor}")
