"""Hadron operators: single hadrons, products, operator files and correlator strings."""

import h5py
import numpy as np
import pytest
from toy import Term, ToyOperator, quiet

from pytortractor import Hadron, Hadrons_from_Strings, ThreeHadron, TwoHadron, clear_caches
from pytortractor.operators import multi_hadron
from pytortractor.operators.hadron import hadron_info_multiplier
from pytortractor.operators.strings import HCounter, PFiner_in1H, extract_wickpath, hdrn_types, is_meson


def write_single_info(path, entries):
    """``entries``: ``{(type, flavor, mom_path, irrep, displacement): (coefficients, structures)}``."""
    with h5py.File(path, "a") as f:
        for (ht, fl, mom, grp, disp), (coefficients, structures) in entries.items():
            structures = np.asarray(structures)
            g = f.create_group(f"{ht}/{fl}/{mom}/{grp}/{disp}")
            g["ivals"] = np.concatenate([[structures.shape[0], structures.shape[1]], structures.reshape(-1)])
            g["dvals"] = np.column_stack([np.real(coefficients), np.imag(coefficients)]).reshape(-1)


def write_multi_info(path, operator_path, coefficients, rows):
    rows = np.asarray(rows)
    with h5py.File(path, "a") as f:
        g = f.create_group(operator_path)
        g["ivals"] = np.concatenate([[rows.shape[0], rows.shape[1]], rows.reshape(-1)])
        g["dvals"] = np.column_stack([np.real(coefficients), np.imag(coefficients)]).reshape(-1)


def meson(path, position, flavor="isovector_du", p=(0, 0, 0), group="A1um", disp="SS_0"):
    return Hadron(File_Info_Path=path, Hadron_Type="meson_operators", Hadron_Position=position, Flavor=flavor,
                  Momentum=p, LGIrrep=group, Displacement=disp)


# ------------------------------------------------------------------------ single hadron
def test_info_from_toy_operator():
    op = ToyOperator((1, 0), [Term(0.5, (1, 3)), Term(2j, (4, 2), (0, 1, 0))], (0, 0, 1))
    info = op.hadron().getInfo()
    assert len(info) == 2
    assert info[0][(1, 0, 0)] == 1 and info[0][(1, 0, 1)] == 3
    assert info[0][(1, 0)] == {"Factor": 0.5, "MomDis": {"MD": "px0_py0_pz1_ddir0"}}
    assert info[1][(1, 0)]["MomDis"] == {"MD": "px0_py0_pz1_ddir1"}
    baryon = ToyOperator((0, 1), [Term(1.0, (1, 2, 3))], baryon=True).hadron().getInfo()
    assert baryon[0][(0, 1, 2)] == 3 and baryon[0][(0, 1)]["MomDis"] == {"MT": "px0_py0_pz0_ddir0"}


def test_info_from_operator_file(tmp_path):
    path = str(tmp_path / "meson_operators.h5")
    coefficients = np.array([0.5 + 0.5j, -1.0])
    structures = [[1, 3, 0, 0, 0], [2, 4, 0, 1, 0]]
    write_single_info(path, {("meson_operators", "isovector_du", "mom_ray_00+", "A2m_1", "SS_1"):
                             (coefficients, structures)})
    hadron = meson(path, (1, 0), p=(0, 0, 1), group="A2m_1", disp="SS_1")
    info = hadron.getInfo()
    assert [i[(1, 0)]["Factor"] for i in info] == list(coefficients)
    assert info[1][(1, 0)]["MomDis"]["MD"] == "px0_py0_pz1_ddir1"


def test_on_axis_momentum_two_reads_unit_momentum_operators(tmp_path):
    path = str(tmp_path / "meson_operators.h5")
    write_single_info(path, {("meson_operators", "isovector_du", "mom_ray_00+", "A2m_1", "SS_0"):
                             (np.array([1.0]), [[1, 1, 0, 0, 0]])})
    hadron = meson(path, (1, 0), p=(0, 0, 2), group="A2m_1")
    assert hadron.getInfo()[0][(1, 0)]["MomDis"]["MD"] == "px0_py0_pz2_ddir0"


def test_scaling_and_conjugation_flags():
    op = ToyOperator((1, 0), [Term(1.0 + 1.0j, (1, 1))])
    scaled = op.hadron() * 3
    assert scaled.getInfo()[0][(1, 0)]["Factor"] == 3 + 3j
    assert (2j * op.hadron()).getInfo()[0][(1, 0)]["Factor"] == 2j * (1 + 1j)


def test_sum_of_hadrons_merges_terms():
    a = ToyOperator((1, 0), [Term(1.0, (1, 1)), Term(2.0, (2, 2))]).hadron()
    b = ToyOperator((1, 0), [Term(0.5, (2, 2)), Term(4.0, (3, 3))]).hadron()
    total = {tuple(int(x) for x in s[:2]): c for c, s in zip(*(a + b).getInfo_Setup()[:2])}
    assert total == {(1, 1): 1.0, (2, 2): 2.5, (3, 3): 4.0}


def test_sum_of_different_hadrons_is_rejected():
    a = ToyOperator((1, 0), [Term(1.0, (1, 1))]).hadron()
    b = ToyOperator((1, 0), [Term(1.0, (1, 1))], (0, 0, 1)).hadron()
    with pytest.raises(TypeError):
        a + b


@pytest.mark.parametrize("missing", ["Hadron_Type", "Hadron_Position", "Flavor", "Momentum", "LGIrrep", "Displacement"])
def test_missing_information_is_rejected(missing):
    kwargs = dict(File_Info_Path="x.h5", Hadron_Type="meson_operators", Hadron_Position=(1, 0), Flavor="f",
                  Momentum=(0, 0, 0), LGIrrep="A", Displacement="SS_0")
    kwargs[missing] = None
    with pytest.raises(ValueError):
        Hadron(**kwargs)


def test_unknown_type_or_missing_source_is_rejected():
    with pytest.raises(ValueError):
        Hadron(File_Info_Path="x.h5", Hadron_Type="gluon_operators", Hadron_Position=(1, 0), Flavor="f",
               Momentum=(0, 0, 0), LGIrrep="A", Displacement="SS_0")
    with pytest.raises(ValueError):
        Hadron(Hadron_Type="meson_operators", Hadron_Position=(1, 0), Flavor="f", Momentum=(0, 0, 0), LGIrrep="A",
               Displacement="SS_0")


def test_products_of_hadrons():
    a = ToyOperator((1, 0), [Term(1.0, (1, 1))]).hadron()
    b = ToyOperator((0, 0), [Term(1.0, (1, 1))]).hadron()
    c = ToyOperator((0, 1), [Term(1.0, (1, 1))]).hadron()
    product = a * b
    assert list(product) == ["combi_0"] and product["combi_0"]["Hadrons"] == [a, b]
    triple = c * product
    assert triple["combi_0"]["Hadrons"] == [c, a, b] and triple["combi_0"]["Factor"] == 1


def test_elemental_combinations():
    a = ToyOperator((1, 0), [Term(1.0, (1, 1)), Term(2.0, (2, 2))]).hadron()
    b = ToyOperator((0, 0), [Term(1.0, (1, 1)), Term(1.0, (1, 2)), Term(1.0, (1, 3))]).hadron()
    combinations = hadron_info_multiplier(a, b)
    assert len(combinations) == 6
    assert all((1, 0) in c and (0, 0) in c and (0, 0, 1) in c for c in combinations)


# ------------------------------------------------------------------- multi-hadron files
@pytest.fixture
def mm_file(tmp_path):
    path = str(tmp_path / "meson_meson_operators.h5")
    coefficients = np.array([0.6 + 0.2j, -0.4j])
    rows = [[0, 0, 1, 0, 1, 0, 0, -1, 0, 2], [1, 0, 0, 0, 3, -1, 0, 0, 0, 1]]
    write_multi_info(path, "/meson_meson_operators/mom_ray_000/T1up_3/S=0_00+_A2m_00-_A2m_0", coefficients, rows)
    return path, coefficients, rows


@pytest.mark.parametrize("time_slice", [0, 1])
def test_two_meson_operator(mm_file, time_slice):
    path, coefficients, rows = mm_file
    clear_caches()
    op = quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1up_3",
               Hadron1=meson("x.h5", (time_slice, 0), p=(0, 0, 1), group="A2m"),
               Hadron2=meson("x.h5", (time_slice, 1), p=(0, 0, -1), group="A2m"), OpNum=0, strangeness=0)
    assert op.getN() == 2
    for i, row in enumerate(rows):
        combi = op.getallCombi()[f"combi_{i}"]
        h1, h2 = combi["Hadrons"]
        assert h1.getMomentum() == tuple(row[0:3]) and h1.getGroup() == f"A2m_{row[4]}"
        assert h2.getMomentum() == tuple(row[5:8]) and h2.getGroup() == f"A2m_{row[9]}"
        assert h1.getHadron_Position() == (time_slice, 0) and h2.getHadron_Position() == (time_slice, 1)
        expected = np.conj(coefficients[i]) if time_slice == 0 else coefficients[i]
        assert combi["Factor"] == expected


def test_two_meson_operator_with_strangeness(tmp_path):
    path = str(tmp_path / "mm.h5")
    write_multi_info(path, "/meson_meson_operators/mom_ray_000/T1u_3/S=1_00+_A2_00-_A2m_0", np.array([1.0]),
                     [[0, 0, 1, 1, 1, 0, 0, -1, 0, 1]])
    op = quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1u_3",
               Hadron1=meson("x.h5", (0, 0), flavor="kaon_su", p=(0, 0, 1), group="A2"),
               Hadron2=meson("x.h5", (0, 1), p=(0, 0, -1), group="A2m"), OpNum=0, strangeness=1)
    combi = op.getallCombi()["combi_0"]
    assert combi["Factor"] == 1 and [h.getFlavor() for h in combi["Hadrons"]] == ["kaon_su", "isovector_du"]


def test_two_meson_operator_errors(mm_file):
    path, _, _ = mm_file
    with pytest.raises(ValueError):
        TwoHadron(File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1up_3",
                  Hadron1=meson("x.h5", (0, 0)), Hadron2=meson("x.h5", (1, 1)), strangeness=0)
    with pytest.raises(ValueError):
        quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1up_3",
              Hadron1=meson("x.h5", (0, 0)), Hadron2=meson("x.h5", (0, 1)))
    with pytest.raises(KeyError):
        quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="A1",
              Hadron1=meson("x.h5", (0, 0)), Hadron2=meson("x.h5", (0, 1)), strangeness=0)


def test_meson_baryon_operator(tmp_path):
    path = str(tmp_path / "mb.h5")
    write_multi_info(path, "/meson_baryon_operators/mom_ray_000/G1u_1/000_A1u_000_G1g_0", np.array([0.5j]),
                     [[0, 0, 0, 1, 0, 0, 0, 2]])
    baryon = Hadron(File_Info_Path="x.h5", Hadron_Type="baryon_operators", Hadron_Position=(1, 1), Flavor="nucleon_uud",
                    Momentum=(0, 0, 0), LGIrrep="G1g", Displacement="SS_0")
    op = quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="G1u_1",
               Hadron1=meson("x.h5", (1, 0), flavor="antikaon_ds", group="A1u"), Hadron2=baryon, OpNum=0)
    combi = op.getallCombi()["combi_0"]
    assert combi["Factor"] == 0.5j
    assert [h.getGroup() for h in combi["Hadrons"]] == ["A1u_1", "G1g_2"]


@pytest.mark.parametrize("third,column", [("meson_operators", 14), ("baryon_operators", 13)])
def test_three_hadron_operator(tmp_path, third, column):
    kind = "meson_meson_meson_operators" if third == "meson_operators" else "meson_meson_baryon_operators"
    path = str(tmp_path / "three.h5")
    # meson 3: momentum, strangeness 0, irrep row 4; baryon: momentum, irrep row 3
    row = [0, 0, 1, 0, 1, 0, 0, -1, 0, 2, 0, 0, 0, 0, 4] if column == 14 else [0, 0, 1, 0, 1, 0, 0, -1, 0, 2, 0, 0, 0, 3]
    write_multi_info(path, f"/{kind}/mom_ray_000/A1_1/S=0_00+_A2m_00-_A2m_000_A1_0", np.array([1.5]), [row])
    h3 = Hadron(File_Info_Path="x.h5", Hadron_Type=third, Hadron_Position=(1, 2), Flavor="f", Momentum=(0, 0, 0),
                LGIrrep="A1", Displacement="SS_0")
    op = quiet(ThreeHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="A1_1",
               Hadron1=meson("x.h5", (1, 0), p=(0, 0, 1), group="A2m"),
               Hadron2=meson("x.h5", (1, 1), p=(0, 0, -1), group="A2m"), Hadron3=h3, OpNum=0, strangeness=0)
    hadrons = op.getallCombi()["combi_0"]["Hadrons"]
    assert hadrons[2].getGroup() == f"A1_{row[column]}"
    assert op.getallCombi()["combi_0"]["Factor"] == 1.5


# The four terms of {isotriplet_kaon_kbar T1up_1 P=[0,0,0] S=0_+00_A2_-00_A2_0} as stored in
# meson_meson_operators.h5: K and Kbar appear in both orders (strangeness columns 3 and 8).
KKBAR_PATH = "/meson_meson_operators/mom_ray_000/T1up_1/S=0_+00_A2_-00_A2_0"
KKBAR_ROWS = [[1, 0, 0, 1, 1, -1, 0, 0, -1, 1], [1, 0, 0, -1, 1, -1, 0, 0, 1, 1],
              [-1, 0, 0, 1, 1, 1, 0, 0, -1, 1], [-1, 0, 0, -1, 1, 1, 0, 0, 1, 1]]
KKBAR_COEFFICIENTS = np.array([1.0, -1.0, -1.0, 1.0])


def kkbar_operator(path, **kwargs):
    return quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1up_1",
                 Hadron1=meson("x.h5", (1, 0), flavor="kaon_su", p=(1, 0, 0), group="A2", disp="SS_1"),
                 Hadron2=meson("x.h5", (1, 1), flavor="antikaon_ds", p=(-1, 0, 0), group="A2", disp="SS_1"),
                 OpNum=0, strangeness=0, **kwargs)


def net_coefficients(op):
    """Coefficient of every distinct product of single-hadron operators of ``op``."""
    net = {}
    for combi in op.getallCombi().values():
        key = tuple((h.getHadron_Position(), h.getFlavor(), tuple(h.getMomentum()), h.getGroup(),
                     h.getDisplacement()) for h in combi["Hadrons"])
        net[key] = net.get(key, 0) + combi["Factor"]
    return {key: value for key, value in net.items() if abs(value) > 1e-14}


def kkbar_key(p_kaon, p_kbar):
    return (((1, 0), "kaon_su", p_kaon, "A2_1", "SS_1"), ((1, 1), "antikaon_ds", p_kbar, "A2_1", "SS_1"))


def test_kkbar_operator_sign_depends_on_isospin(tmp_path):
    """Terms that list Kbar before K enter with (-1)^(1-I): added for I = 1, subtracted for
    I = 0 (README of the meson-meson operator files)."""
    path = str(tmp_path / "mm.h5")
    write_multi_info(path, KKBAR_PATH, KKBAR_COEFFICIENTS, KKBAR_ROWS)
    # I = 1: the P-wave K Kbar operator 2 [K(+x) Kbar(-x) - K(-x) Kbar(+x)]
    assert net_coefficients(kkbar_operator(path, isospin=1)) == {
        kkbar_key((1, 0, 0), (-1, 0, 0)): 2.0, kkbar_key((-1, 0, 0), (1, 0, 0)): -2.0}
    # I = 0: there is no K Kbar P-wave with these quantum numbers, the operator vanishes
    assert net_coefficients(kkbar_operator(path, isospin=0)) == {}
    # the swapped terms take momentum and irrep row of the other column
    op = kkbar_operator(path, isospin=1)
    kaon, kbar = op.getallCombi()["combi_1"]["Hadrons"]
    assert (kaon.getFlavor(), kaon.getMomentum()) == ("kaon_su", (-1, 0, 0))
    assert (kbar.getFlavor(), kbar.getMomentum()) == ("antikaon_ds", (1, 0, 0))
    assert op.getallCombi()["combi_1"]["Factor"] == -1.0


def test_kkbar_operator_needs_its_isospin(tmp_path):
    path = str(tmp_path / "mm.h5")
    write_multi_info(path, KKBAR_PATH, KKBAR_COEFFICIENTS, KKBAR_ROWS)
    with pytest.raises(ValueError, match="isospin"):
        kkbar_operator(path)
    with pytest.raises(ValueError, match="isospin"):
        kkbar_operator(path, isospin=0.5)
    # an operator that lists the mesons in one order only does not need it
    single = str(tmp_path / "single.h5")
    write_multi_info(single, KKBAR_PATH, KKBAR_COEFFICIENTS[[0, 2]], [KKBAR_ROWS[0], KKBAR_ROWS[2]])
    assert len(kkbar_operator(single).getallCombi()) == 2


def test_strangeness_columns_must_match_the_flavours(tmp_path):
    path = str(tmp_path / "mm.h5")
    # strangeness columns of a K pi term for two pions
    write_multi_info(path, "/meson_meson_operators/mom_ray_000/T1u_3/S=0_00+_A2m_00-_A2m_0", np.array([1.0]),
                     [[0, 0, 1, 1, 1, 0, 0, -1, 0, 1]])
    with pytest.raises(ValueError, match="strangeness"):
        quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1u_3",
              Hadron1=meson("x.h5", (0, 0), p=(0, 0, 1), group="A2m"),
              Hadron2=meson("x.h5", (0, 1), p=(0, 0, -1), group="A2m"), OpNum=0, strangeness=0)
    # only a K and a Kbar may be listed in the opposite order: a K pi term with the pion first
    path = str(tmp_path / "kpi.h5")
    write_multi_info(path, "/meson_meson_operators/mom_ray_000/T1u_3/S=1_00+_A2_00-_A2m_0", np.array([1.0]),
                     [[0, 0, -1, 0, 1, 0, 0, 1, 1, 1]])
    with pytest.raises(ValueError, match="strangeness"):
        quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1u_3",
              Hadron1=meson("x.h5", (0, 0), flavor="kaon_su", p=(0, 0, 1), group="A2"),
              Hadron2=meson("x.h5", (0, 1), p=(0, 0, -1), group="A2m"), OpNum=0, strangeness=1, isospin=0.5)


@pytest.mark.parametrize("isospin,sign", [(0, -1), (1, 1)])
def test_swapped_kkbar_terms_take_irrep_and_displacement_of_their_column(tmp_path, isospin, sign):
    """In a term with the Kbar in the first column, the K takes momentum, irrep and
    displacement of the second column, the Kbar those of the first."""
    path = str(tmp_path / "mm.h5")
    write_multi_info(path, "/meson_meson_operators/mom_ray_000/T1up_1/S=0_+00_A1u_-00_A2_0", np.array([1.0, 0.5]),
                     [[1, 0, 0, 1, 1, -1, 0, 0, -1, 2], [1, 0, 0, -1, 3, -1, 0, 0, 1, 4]])
    op = quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1up_1",
               Hadron1=meson("x.h5", (1, 0), flavor="kaon_su", p=(1, 0, 0), group="A1u", disp="SS_0"),
               Hadron2=meson("x.h5", (1, 1), flavor="antikaon_ds", p=(-1, 0, 0), group="A2", disp="SD_1"),
               OpNum=0, strangeness=0, isospin=isospin)

    def describe(h):
        return h.getHadron_Position(), h.getFlavor(), tuple(h.getMomentum()), h.getGroup(), h.getDisplacement()

    first, second = op.getallCombi()["combi_0"], op.getallCombi()["combi_1"]
    assert [describe(h) for h in first["Hadrons"]] == [((1, 0), "kaon_su", (1, 0, 0), "A1u_1", "SS_0"),
                                                       ((1, 1), "antikaon_ds", (-1, 0, 0), "A2_2", "SD_1")]
    assert first["Factor"] == 1.0
    assert [describe(h) for h in second["Hadrons"]] == [((1, 0), "kaon_su", (-1, 0, 0), "A2_4", "SD_1"),
                                                        ((1, 1), "antikaon_ds", (1, 0, 0), "A1u_3", "SS_0")]
    assert second["Factor"] == sign * 0.5


@pytest.fixture
def kkbar_pi_file(tmp_path):
    """A K Kbar pi operator whose terms list K and Kbar in both orders."""
    path = str(tmp_path / "mmm.h5")
    rows = [[1, 0, 0, 1, 1, -1, 0, 0, -1, 2, 0, 0, 0, 0, 1],
            [-1, 0, 0, -1, 2, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1]]
    write_multi_info(path, "/meson_meson_meson_operators/mom_ray_000/A1um_1/S=0_+00_A2_-00_A2_000_A1um_0",
                     np.array([0.5, 0.25]), rows)
    return path


def kkbar_pi_operator(path, flavor3="isovector_du", **kwargs):
    return quiet(ThreeHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="A1um_1",
                 Hadron1=meson("x.h5", (1, 0), flavor="kaon_su", p=(1, 0, 0), group="A2"),
                 Hadron2=meson("x.h5", (1, 1), flavor="antikaon_ds", p=(-1, 0, 0), group="A2"),
                 Hadron3=meson("x.h5", (1, 2), flavor=flavor3, p=(0, 0, 0), group="A1um"),
                 OpNum=0, strangeness=0, **kwargs)


@pytest.mark.parametrize("pair_isospin,sign", [(0, -1), (1, 1)])
def test_three_meson_operator_with_kkbar_pair(kkbar_pi_file, pair_isospin, sign):
    op = kkbar_pi_operator(kkbar_pi_file, pair_isospin=pair_isospin)
    first, second = op.getallCombi()["combi_0"], op.getallCombi()["combi_1"]
    assert first["Factor"] == 0.5 and second["Factor"] == sign * 0.25
    kaon, kbar, pion = second["Hadrons"]
    assert (kaon.getMomentum(), kaon.getGroup()) == ((1, 0, 0), "A2_1")
    assert (kbar.getMomentum(), kbar.getGroup()) == ((-1, 0, 0), "A2_2")
    assert pion.getGroup() == "A1um_1"


def test_three_meson_operator_errors(kkbar_pi_file):
    with pytest.raises(ValueError, match="pair_isospin"):
        kkbar_pi_operator(kkbar_pi_file)
    # the strangeness column of meson 3 says pion, Hadron3 is a kaon
    with pytest.raises(ValueError, match="meson 3"):
        kkbar_pi_operator(kkbar_pi_file, flavor3="kaon_su", pair_isospin=1)


def test_products_of_multi_hadron_operators(mm_file):
    path, coefficients, _ = mm_file
    sink = quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1up_3",
                 Hadron1=meson("x.h5", (1, 0), p=(0, 0, 1), group="A2m"),
                 Hadron2=meson("x.h5", (1, 1), p=(0, 0, -1), group="A2m"), strangeness=0)
    source = quiet(TwoHadron, File_Info_Path=path, Total_Momentum=(0, 0, 0), LGIrrep="T1up_3",
                   Hadron1=meson("x.h5", (0, 0), p=(0, 0, 1), group="A2m"),
                   Hadron2=meson("x.h5", (0, 1), p=(0, 0, -1), group="A2m"), strangeness=0)
    product = sink * source
    assert len(product) == 4
    factors = sorted(abs(c["Factor"]) for c in product.values())
    expected = sorted(abs(a * np.conj(b)) for a in coefficients for b in coefficients)
    np.testing.assert_allclose(factors, expected)
    single = ToyOperator((1, 0), [Term(1.0, (1, 1))]).hadron()
    assert len(single * source) == 2 and len(source * single) == 2


def test_operator_tables_are_read_once_and_copied(mm_file):
    path, _, _ = mm_file
    clear_caches()
    first = multi_hadron._read_operator_table(path, "/meson_meson_operators/mom_ray_000/T1up_3/S=0_00+_A2m_00-_A2m_0", 1)
    first[1][0] = 99
    second = multi_hadron._read_operator_table(path, "/meson_meson_operators/mom_ray_000/T1up_3/S=0_00+_A2m_00-_A2m_0", 1)
    assert second[1][0] != 99
    assert len(multi_hadron._TABLES) == 1
    source = multi_hadron._read_operator_table(path, "/meson_meson_operators/mom_ray_000/T1up_3/S=0_00+_A2m_00-_A2m_0", 0)
    np.testing.assert_array_equal(source[1], np.conj(second[1]))


# ------------------------------------------------------------------ correlator strings
@pytest.fixture
def info_dir(tmp_path, monkeypatch):
    info = tmp_path / "Hadron_Info"
    info.mkdir()
    (tmp_path / "work").mkdir()
    write_multi_info(str(info / "meson_meson_operators.h5"),
                     "/meson_meson_operators/mom_ray_000/T1up_3/S=0_00+_A2m_00-_A2m_0", np.array([1.0]),
                     [[0, 0, 1, 0, 1, 0, 0, -1, 0, 1]])
    monkeypatch.chdir(tmp_path / "work")
    return info


def test_single_hadron_strings(info_dir):
    parsed = Hadrons_from_Strings(string="<Corr>{pion P=[0, 0, 1] A2m_1 SS_1} {kaon P=[1,-1,0] A1u_1 SD_2}</Corr>")
    sink, source = parsed.get_Hadrons()
    assert parsed.get_Wickpath() == "pion_kaon"
    assert sink.getHadron_Position() == (1, 0) and source.getHadron_Position() == (0, 0)
    assert sink.getFlavor() == "isovector_du" and source.getFlavor() == "kaon_su"
    assert sink.getMomentum() == (0, 0, 1) and source.getMomentum() == (1, -1, 0)
    assert sink.getGroup() == "A2m_1" and source.getDisplacement() == "SD_2"
    assert sink.getFile_Info_Path() == "../Hadron_Info/meson_operators.h5"


def test_baryon_string_keeps_dlen(info_dir):
    parsed = Hadrons_from_Strings(string="<Corr>{nucleon P=[0,0,0] G1g_1 SS_0} {pion P=[0,0,0] A1um_1 SS_0}</Corr>",
                                  dlen="dlen0")
    nucleon, pion = parsed.get_Hadrons()
    assert nucleon.getHadron_Type() == "baryon_operators" and nucleon.getDlen() == "dlen0"
    assert pion.getDlen() is None


def test_current_strings(info_dir):
    parsed = Hadrons_from_Strings(string="<Corr>{J pion P=[0,0,1] A2m_1 SS_1} {pion P=[0,0,1] A2m_1 SS_1}</Corr>")
    current, source = parsed.get_Hadrons()
    assert parsed.get_Wickpath() == "Jpion_pion"
    assert current.getHadron_Position() == (2, 0) and source.getHadron_Position() == (0, 0)
    parsed = Hadrons_from_Strings(
        string="<Corr>{pion P=[0,0,0] A1um_1 SS_0} {J eta P=[0,0,0] A1up_1 SS_0} {pion P=[0,0,0] A1um_1 SS_0}</Corr>")
    sink, current, source = parsed.get_Hadrons()
    assert parsed.get_Wickpath() == "pion_Jeta_pion"
    assert [h.getHadron_Position() for h in (sink, current, source)] == [(1, 0), (2, 0), (0, 0)]


def test_two_hadron_string(info_dir):
    string = ("<Corr>{pion P=[0,0,0] T1up_3 SS_0} "
              "{isotriplet_pion_pion T1up_3 P=[0,0,1] A2m SS_1 P=[0,0,-1] A2m SS_1}</Corr>")
    parsed = quiet(Hadrons_from_Strings, string=string, strangeness=0)
    sink, source = quiet(parsed.get_Hadrons)
    assert quiet(parsed.get_Wickpath) == "pion_isotriplet_pion_pion"
    assert isinstance(source, TwoHadron)
    h1, h2 = source.getallCombi()["combi_0"]["Hadrons"]
    assert h1.getHadron_Position() == (0, 0) and h2.getHadron_Position() == (0, 1)
    assert h1.getMomentum() == (0, 0, 1) and h2.getMomentum() == (0, 0, -1)


@pytest.mark.parametrize("label,isospin", [("isosinglet", 0), ("isotriplet", 1)])
def test_kkbar_string_passes_the_isospin_of_its_name(tmp_path, monkeypatch, label, isospin):
    (tmp_path / "Hadron_Info").mkdir()
    (tmp_path / "work").mkdir()
    write_multi_info(str(tmp_path / "Hadron_Info" / "meson_meson_operators.h5"), KKBAR_PATH, KKBAR_COEFFICIENTS,
                     KKBAR_ROWS)
    monkeypatch.chdir(tmp_path / "work")
    string = (f"<Corr>{{{label}_kaon_kbar T1up_1 P=[1,0,0] A2 SS_1 P=[-1,0,0] A2 SS_1}} "
              "{pion P=[0,0,0] T1up_1 SS_0}</Corr>")
    sink, _ = quiet(quiet(Hadrons_from_Strings, string=string, strangeness=0).get_Hadrons)
    assert isinstance(sink, TwoHadron) and sink.isospin == isospin
    expected = {kkbar_key((1, 0, 0), (-1, 0, 0)): 2.0, kkbar_key((-1, 0, 0), (1, 0, 0)): -2.0} if isospin else {}
    assert net_coefficients(sink) == expected


def test_string_helpers():
    assert HCounter("pion P=[0,0,0] A SS_0") == 1
    assert HCounter("x T P=[0,0,1] A SS_1 P=[0,0,-1] A SS_1") == 2
    assert PFiner_in1H("pion P=[1, -2, 3] A1 SS_0") == (1, -2, 3)
    assert extract_wickpath(["J kaon P=[0,0,0] T1u_3 SS_0", "isodoublet_kaon_pion T1u_3 P=[0,0,1]"]) == \
        "Jkaon_isodoublet_kaon_pion"
    assert is_meson("phi") and not is_meson("lambda")
    assert hdrn_types["kbar"] == "antikaon_ds" and hdrn_types["Sigma"] == "sigma_uds"


def test_correlator_catalog():
    from pytortractor.operators.catalog import single_meson_correlators

    assert len(single_meson_correlators) == 114
    for string in single_meson_correlators:
        assert string.startswith("<Corr>{") and string.endswith("}</Corr>") and string.count("{") == 2
