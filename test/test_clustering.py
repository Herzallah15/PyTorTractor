"""Reduction of Wick diagrams to connected, de-duplicated tensor contractions."""

import numpy as np
import pytest
from toy import quiet

from pytortractor.clustering.extractor import Perambulator_Flavor, cluster_extractor
from pytortractor.clustering.topology import Diagram, Diagram_Container, Perambulator, Perambulator_Container
from pytortractor.wick.hadrons import bar
from pytortractor.wick.states import Eta, Kaon, Pion


def peram(q, qbar, flavor="Light"):
    q, qbar = np.array(q), np.array(qbar)
    return Perambulator(q, qbar, q[:2], qbar[:2], flavor)


def test_perambulator_equality():
    assert peram((1, 0, 1), (0, 0, 1)) == peram((1, 0, 1), (0, 0, 1))
    assert not peram((1, 0, 1), (0, 0, 1)) == peram((1, 0, 1), (0, 0, 0))
    assert not peram((1, 0, 1), (0, 0, 1)) == peram((1, 0, 1), (0, 0, 1), "Strange")
    with pytest.raises(TypeError):
        peram((1, 0, 1), (0, 0, 1)) == 3


def test_container_equality_ignores_order():
    a, b, c = peram((1, 0, 1), (0, 0, 1)), peram((0, 0, 0), (1, 0, 0)), peram((1, 1, 1), (0, 1, 1))
    assert Perambulator_Container(a, b) == Perambulator_Container(b, a)
    assert not Perambulator_Container(a, b) == Perambulator_Container(a, c)
    assert not Perambulator_Container(a, b) == Perambulator_Container(a, b, c)
    assert (a * b).getPerambulators() == [a, b]
    assert len((a * b * c).getPerambulators()) == 3


def test_hadrons_of_a_container():
    container = Perambulator_Container(peram((1, 0, 1), (0, 0, 1)), peram((0, 0, 0), (1, 0, 0)))
    assert container.getHadrons() == {(1, 0), (0, 0)}


def test_connected_diagram_is_one_cluster():
    clusters = Diagram(0, peram((1, 0, 1), (0, 0, 1)), peram((0, 0, 0), (1, 0, 0))).organize()
    assert {frozenset(k) for k in clusters} == {frozenset({(1, 0), (0, 0)})}


def test_disconnected_diagram_splits_into_clusters():
    diagram = Diagram(3, peram((1, 0, 1), (1, 0, 0)), peram((0, 0, 0), (0, 0, 1)))
    clusters = diagram.organize()
    assert len(clusters) == 2
    assert {frozenset(k) for k in clusters} == {frozenset({(1, 0)}), frozenset({(0, 0)})}
    assert all(list(v) == [(3,)] for v in clusters.values())


def test_two_pion_box_and_direct_diagrams():
    direct = Diagram(0, peram((1, 0, 1), (0, 0, 1)), peram((0, 0, 0), (1, 0, 0)),
                     peram((1, 1, 1), (0, 1, 1)), peram((0, 1, 0), (1, 1, 0))).organize()
    box = Diagram(1, peram((1, 0, 1), (0, 0, 1)), peram((0, 0, 0), (1, 1, 0)),
                  peram((1, 1, 1), (0, 1, 1)), peram((0, 1, 0), (1, 0, 0))).organize()
    assert len(direct) == 2 and len(box) == 1


def test_identical_clusters_of_different_diagrams_are_merged():
    """Two diagrams with the same source loop share that cluster."""
    loop = (peram((0, 0, 0), (0, 0, 1)),)
    d0 = Diagram(0, peram((1, 0, 1), (1, 0, 0)), *loop).organize()
    d1 = Diagram(1, peram((1, 0, 1), (1, 0, 0), "Strange"), *loop).organize()
    merged = Diagram_Container([d0, d1]).do_clustering()
    source = [v for k, v in merged.items() if set(k) == {(0, 0)}][0]
    assert list(source) == [(0, 1)]
    sink = [v for k, v in merged.items() if set(k) == {(1, 0)}][0]
    assert sorted(sink) == [(0,), (1,)]


def test_flavor_codes():
    assert Perambulator_Flavor(np.array([7, 7, 7])) == "Light"
    assert Perambulator_Flavor(np.array([8, 8, 8])) == "Strange"
    assert Perambulator_Flavor(np.array([9, 9, 9])) == "Charm"
    with pytest.raises(ValueError):
        Perambulator_Flavor(np.array([1, 1, 1]))


@pytest.mark.parametrize("name,op,n_clusters,n_diagrams", [("pi", Pion(1), 1, 1), ("K", Kaon(1 / 2), 1, 1),
                                                            ("eta", Eta(), 3, 2)])
def test_cluster_extractor(wick, name, op, n_clusters, n_diagrams):
    path = wick(f"clusters_{name}", (1, op), (0, bar(op)))
    clusters, factors = quiet(cluster_extractor, Path_Diagrams=path)
    assert len(factors) == n_diagrams
    assert len(clusters) == n_clusters
    numbers = sorted(n for inner in clusters.values() for key in inner for n in key)
    assert set(numbers) == set(range(n_diagrams))
