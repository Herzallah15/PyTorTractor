"""Naming of momenta and displacements in the operator and mode files."""

import numpy as np
import pytest
from toy import Term, ToyOperator

from pytortractor.indices import SG_Cindex_map, SG_Xindex_map, index_map, stack_index_map
from pytortractor.operators.naming import ddir, momentum, momentumMH


@pytest.mark.parametrize("p,path", [
    ((0, 0, 0), "mom_ray_000"),
    ((0, 0, 1), "mom_ray_00+"),
    ((0, -1, 0), "mom_ray_0-0"),
    ((1, 0, 0), "mom_ray_+00"),
    ((0, 0, 2), "mom_ray_00#"),
    ((-2, 0, 0), "mom_ray_=00"),
    ((0, 3, 0), "mom_ray_0T0"),
    ((0, 0, -3), "mom_ray_00t"),
    ((1, 1, 1), "mom_ray_+++"),
    ((1, -1, 1), "mom_ray_+-+"),
    ((2, 2, 2), "mom_ray_+++"),
    ((1, -1, 0), "mom_ray_+-0"),
    ((0, 1, 1), "mom_ray_0++"),
    ((1, 0, -1), "mom_ray_+0-"),
    ((1, 1, 2), "mom_ray_++#"),
    ((2, 1, 1), "mom_ray_#++"),
    ((1, 2, 1), "mom_ray_+#+"),
    ((0, 1, 2), "mom_ray_0+#"),
    ((-1, 2, 0), "mom_ray_-#0"),
])
def test_momentum_path(p, path):
    assert momentum(p)["mom_path"] == path
    assert momentum(p)["int_value"] == f"px{p[0]}_py{p[1]}_pz{p[2]}"


@pytest.mark.parametrize("p,label", [((0, 0, 0), "000"), ((1, -1, 2), "+-#"), ((-2, 3, -3), "=Tt")])
def test_momentum_label_of_multi_hadron_operators(p, label):
    assert momentumMH(p) == label


@pytest.mark.parametrize("path,kind,dlen,label", [
    ((0, 0, 0), None, None, "ddir0"),
    ((0, 0, 0), "Triplet", "dlen0", "ddir0_dlen0"),
    ((0, 0, 0), "Doublet", 0, "ddir0_dlen0"),
    ((2, 0, 0), "Triplet", None, "ddir2"),
    ((0, -1, 0), "Triplet", None, "ddir0_-1_0"),
    ((0, 0, 3), "Triplet", None, "ddir00_3"),
    ((0, 0, 3), "Triplet", 2, "ddir00_3_dlen2"),
    ((0, 1, 0), "Doublet", None, "ddir1"),
    ((0, -2, 0), "Doublet", "dlen1", "ddir-2_dlen1"),
])
def test_displacement_label(path, kind, dlen, label):
    assert ddir(np.array(path), DT_Specifier=kind, dlen=dlen) == label


@pytest.mark.parametrize("path,kind,dlen", [
    ((0, 0, 0), None, "dlen1"),
    ((1, 1, 0), "Triplet", None),
    ((1, 0, 0), "Doublet", None),
])
def test_displacement_label_errors(path, kind, dlen):
    with pytest.raises(ValueError):
        ddir(np.array(path), DT_Specifier=kind, dlen=dlen)


@pytest.mark.parametrize("p,plain,modified", [
    ((0, 0, 2), "mom_ray_00#", "mom_ray_00+"),
    ((0, -2, 0), "mom_ray_0=0", "mom_ray_0-0"),
    ((2, 0, 0), "mom_ray_#00", "mom_ray_+00"),
    ((1, 1, 2), "mom_ray_++#", "mom_ray_++#"),
    ((0, 0, 1), "mom_ray_00+", "mom_ray_00+"),
])
def test_on_axis_momenta_use_unit_momentum_coefficients(p, plain, modified):
    hadron = ToyOperator((1, 0), [Term(1.0, (1, 1))], p).hadron()
    assert hadron.getMomentum_Path() == plain
    assert hadron.getMomentum_Path(modify=True) == modified


def test_index_letters_are_unique():
    quark_letters = list(index_map.values())
    assert len(quark_letters) == len(set(quark_letters)) == 24
    stacking = set(stack_index_map.values())
    sparse = set(SG_Cindex_map.values()) | set(SG_Xindex_map.values())
    assert not stacking & set(quark_letters)
    assert not sparse & (set(quark_letters) | stacking)
    for hadron in range(4):
        assert SG_Xindex_map[(2, hadron, 0)] == SG_Xindex_map[(2, hadron, 1)]
        assert SG_Cindex_map[(2, hadron, 0)] == SG_Cindex_map[(2, hadron, 1)]
