"""Checks of version_1 that do not use stored correlator values of PyTorTractor itself,
plus a check of the currents with hand-built mode doublets.

* Miguel's results: sigma and pion at ``t_snk = 4`` on configuration 5
  (section "Testing Using Miguels Results" of ``version_1/Main/Main.ipynb``).
* The nucleon two-point function against a formula from Colin's book, written out with
  ``einsum`` (section "Testing Using identites from Colin's Book").
* Hermiticity of the KKbar correlation matrix at equal times (printed, not asserted, in
  ``version_1/Main/Main.ipynb``).
* Currents J pi with hand-built mode doublets (unit matrices) for the eight currents
  A0..A3, V0..V3 stored in ``current_operators.h5`` (built from gamma matrices).  The
  reference is the contraction written out by hand from the files.
"""

import h5py
import numpy as np
import pytest

from regression_references import COLIN_NUCLEON, MIGUEL
from regression_support import assert_matches, data_path, quiet, require

WICK = "Basic_Tests.hdf5"


# ---------------------------------------------------------------------------- Miguel
@pytest.mark.parametrize("name", sorted(MIGUEL))
def test_miguel(name, request, device):
    """version_1 compared the signed difference (``tst.real > 1e-12``), so a too small
    result always passed; here the absolute difference is compared."""
    entry = MIGUEL[name]
    require(WICK, "meson_operators.h5", "mode_doublets_5.hdf5", *entry["perambulators"])
    doublets = request.getfixturevalue("doublets_config5")
    from pytortractor import Hadrons_from_Strings, PyCorrTorch, PyTor_Perambulator

    light = quiet(PyTor_Perambulator, Path_Perambulator=[data_path(p) for p in entry["perambulators"]],
                  Device=device, Double_Reading=True, cplx128=True)
    perambulators = {"Light": light, "Strange": None, "Charm": None}
    info = quiet(Hadrons_from_Strings, string=entry["string"], **entry["options"])
    correlator = quiet(PyCorrTorch, SinkTime=4, SourceTime=0, Hadrons=quiet(info.get_Hadrons),
                       Path_Wicktract=data_path(WICK), Wick_subpath=quiet(info.get_Wickpath))
    value = quiet(correlator.TorchTractor, All_Perambulators=perambulators, ModeDoublets=doublets,
                  ModeTriplets=None)
    assert_matches(f"{name} (Miguel)", [value], [entry["reference"]], entry["tolerance"], times=[4])


# ----------------------------------------------------------------- Colin's nucleon
def nucleon_formula(perambulators, triplets, t):
    """Nucleon (average of the rows G1g_1 and G1g_2) from Colin's book, as in version_1."""
    import torch

    P = perambulators[f"srcTime0_snkTime{t}"]
    sink = triplets[f"px0_py0_pz0_ddir0_t{t}"]
    source = triplets["px0_py0_pz0_ddir0_t0"].conj()

    def term(a, b, c):
        return torch.einsum("klm,KLM,kK,lL,mM->", sink, source, a, b, c)

    cn1 = term(P[0, 0], P[0, 0], P[1, 1]) - term(P[0, 0], P[0, 1], P[1, 0])
    cn2 = term(P[1, 1], P[0, 0], P[1, 1]) - term(P[1, 1], P[0, 1], P[1, 0])
    return 3 * (cn1.item() + cn2.item()) / 2


def test_nucleon_against_colins_formula(request, device):
    require(WICK, "baryon_operators.h5", "perambs_ud_1.hdf5", "mode_doublets_1.hdf5")
    compressed = request.getfixturevalue("triplets_compressed")
    from pytortractor import Hadrons_from_Strings, PyCorrTorch, PyTor_MDoublet, PyTor_Perambulator

    light = quiet(PyTor_Perambulator, Path_Perambulator=data_path("perambs_ud_1.hdf5"), Device=device,
                  Double_Reading=False, cplx128=True)
    perambulators = {"Light": light, "Strange": None, "Charm": None}
    doublets = quiet(PyTor_MDoublet, Path_ModeDoublet=data_path("mode_doublets_1.hdf5"), Device=device,
                     cplx128=True)
    # the operators are built without dlen, so their triplets are looked up without "_dlen0"
    times = COLIN_NUCLEON["times"]
    triplets = {f"px0_py0_pz0_ddir0_t{t}": compressed[f"px0_py0_pz0_ddir0_dlen0_t{t}"] for t in range(times)}
    rows = []
    for string in COLIN_NUCLEON["strings"]:
        info = quiet(Hadrons_from_Strings, string=string, **COLIN_NUCLEON["options"])
        hadrons, sub_path = quiet(info.get_Hadrons), quiet(info.get_Wickpath)
        values = []
        for t in range(times):
            correlator = quiet(PyCorrTorch, SinkTime=t, SourceTime=0, Hadrons=hadrons,
                               Path_Wicktract=data_path(WICK), Wick_subpath=sub_path)
            values.append(quiet(correlator.TorchTractor, All_Perambulators=perambulators,
                                ModeDoublets=doublets, ModeTriplets=triplets))
        rows.append(values)
    average = [(a + b) / 2 for a, b in zip(*rows)]
    expected = [nucleon_formula(light, triplets, t) for t in range(times)]
    assert_matches("nucleon vs. Colin's formula", average, expected, COLIN_NUCLEON["tolerance"])


# ------------------------------------------------------------- KKbar hermiticity
KKBAR_SS_SD = ("<Corr>{isosinglet_kaon_kbar A1gp_1 P=[0,0,0] A1u SS_0 P=[0,0,0] A1u SS_0} "
               "{isosinglet_kaon_kbar A1gp_1 P=[0,0,0] A1u SS_0 P=[0,0,0] A1u SD_1}</Corr>")
KKBAR_SD_SS = ("<Corr>{isosinglet_kaon_kbar A1gp_1 P=[0,0,0] A1u SS_0 P=[0,0,0] A1u SD_1} "
               "{isosinglet_kaon_kbar A1gp_1 P=[0,0,0] A1u SS_0 P=[0,0,0] A1u SS_0}</Corr>")


def test_kkbar_correlation_matrix_is_hermitian_at_equal_times(request):
    """``C_{SS,SD}(t, t) = C_{SD,SS}(t, t)*`` for t_snk = t_src = t.

    The identity relies on gamma_5-hermiticity of the perambulators.  The file stores the
    backward perambulators from separate solves, which fulfil it only to the solver
    precision (relative 1e-9 to 1e-7), so the identity is checked to a relative 1e-8.
    """
    require(WICK, "meson_operators.h5", "meson_meson_operators.h5")
    config1 = request.getfixturevalue("config1")
    triplets = request.getfixturevalue("triplets_compressed")
    from pytortractor import Hadrons_from_Strings, PyCorrTorch

    def evaluate(string, t):
        info = quiet(Hadrons_from_Strings, string=string, dlen="dlen0", strangeness=0)
        correlator = quiet(PyCorrTorch, SinkTime=t, SourceTime=t, Hadrons=quiet(info.get_Hadrons),
                           Path_Wicktract=data_path(WICK), Wick_subpath=quiet(info.get_Wickpath))
        return complex(quiet(correlator.TorchTractor, All_Perambulators=config1["perambulators"],
                             ModeDoublets=config1["doublets"], ModeTriplets=triplets))

    left = [evaluate(KKBAR_SS_SD, t) for t in range(8)]
    right = [evaluate(KKBAR_SD_SS, t).conjugate() for t in range(8)]
    scale = max(abs(v) for v in right)
    assert_matches("C_{SS,SD}(t,t) vs C_{SD,SS}(t,t)*", left, right, 1e-8 * scale)


# ------------------------------------------------- currents with unit mode doublets
GAMMA_5 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=complex)
GAMMA_4 = np.diag([1, 1, -1, -1]).astype(complex)
GAMMA_1 = 1j * np.array([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=complex)
GAMMA_2 = 1j * np.array([[0, 0, 0, 1j], [0, 0, -1j, 0], [0, -1j, 0, 0], [1j, 0, 0, 0]], dtype=complex)
GAMMA_3 = 1j * np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], dtype=complex)
# the currents A0..A3, V0..V3, keyed by the irrep row they are stored under in current_operators.h5
CURRENTS = {
    "A1um_1": GAMMA_5,                                  # A0
    "T1gm_1": -1j * GAMMA_5 @ GAMMA_1 @ GAMMA_4,        # A1
    "T1gm_2": -1j * GAMMA_5 @ GAMMA_2 @ GAMMA_4,        # A2
    "T1gm_3": -1j * GAMMA_5 @ GAMMA_3 @ GAMMA_4,        # A3
    "A1gp_1": GAMMA_4 @ GAMMA_4,                        # V0
    "T1up_1": -1j * GAMMA_1 @ GAMMA_4,                  # V1
    "T1up_2": -1j * GAMMA_2 @ GAMMA_4,                  # V2
    "T1up_3": -1j * GAMMA_3 @ GAMMA_4,                  # V3
}
CURRENT_TIMES = 8


def operator_terms(path, irrep):
    """``[(coefficient, (spin of quark 0, spin of quark 1)), ...]`` read directly from the file."""
    with h5py.File(path, "r") as f:
        group = f[f"meson_operators/isovector_du/mom_ray_000/{irrep}/SS_0"]
        ivals, dvals = group["ivals"][:], group["dvals"][:]
    n, width = int(ivals[0]), int(ivals[1])
    rows = ivals[2:].reshape(n, width)
    coefficients = dvals.reshape(n, 2) @ np.array([1, 1j])
    return [(c, (int(r[0]), int(r[1]))) for c, r in zip(coefficients, rows)]


def sparse_block(path, t_src, t_current):
    """Sparse-grid perambulator ``[sink spin, source spin, site, colour, eigvec]``, read directly."""
    with h5py.File(path, "r") as f:
        root = f["PerambulatorSparseGridData"]
        header = root.attrs["Header"]
        header = header.decode() if isinstance(header, bytes) else header
        nev = int(header.split("<NumberLaphEigvecs>")[1].split("</NumberLaphEigvecs>")[0])
        group = root[f"srcTime{t_src}_snkTime{t_current}"]
        length = group["srcSpin1"]["snkSpin1"]["re"].shape[0]
        block = np.empty((4, 4, length // (3 * nev), 3, nev), dtype=complex)
        for i in range(4):
            for j in range(4):
                data = group[f"srcSpin{j + 1}"][f"snkSpin{i + 1}"]
                block[i, j] = (data["re"][:] + 1j * data["im"][:]).reshape(-1, 3, nev)
    return block


def current_by_hand(current_terms, source_terms, forward, doublet):
    """J pi+ with pi+ = dbar u and zero momentum; one Wick diagram with sign -1:
    u: current quark 1 <- source antiquark 1 (sparse-grid perambulator source -> current),
    d: source quark 0 <- current antiquark 0 (backward, from gamma_5 gamma_4 hermiticity).
    The source operator enters complex conjugated, the current not."""
    gm = GAMMA_5 @ GAMMA_4
    backward = np.conj(np.swapaxes(np.einsum("ij,jn...,nk->ik...", gm, forward, gm), 0, 1))
    total = 0j
    for c_j, s_j in current_terms:
        for c_s, s_s in source_terms:
            total += c_j * np.conj(c_s) * np.einsum(
                "ab,xcb,xca->", np.conj(doublet),
                forward[s_j[1] - 1, s_s[1] - 1], backward[s_s[0] - 1, s_j[0] - 1])
    return -total


@pytest.mark.parametrize("irrep", list(CURRENTS))
def test_current_operator_file_holds_the_gamma_matrices(irrep):
    require("current_operators.h5")
    matrix = np.zeros((4, 4), dtype=complex)
    for coefficient, (s0, s1) in operator_terms(data_path("current_operators.h5"), irrep):
        matrix[s0 - 1, s1 - 1] += coefficient
    np.testing.assert_allclose(matrix, CURRENTS[irrep], rtol=0, atol=1e-14)


def test_current_diagram_matches_derivation():
    require(WICK)
    with h5py.File(data_path(WICK), "r") as f:
        results = f["Jpion_pion"]["Results"]
        assert results.attrs["number_of_diagrams"] == 1
        factor = results["Diagram_0"]["Factor"][()]
        topology = results["Diagram_0"]["Topology"][:].tolist()
    assert factor == -1
    assert sorted(map(str, topology)) == sorted(map(str, [[[2, 0, 1], [0, 0, 1], [7, 7, 7]],
                                                          [[0, 0, 0], [2, 0, 0], [7, 7, 7]]]))


@pytest.mark.parametrize("irrep", list(CURRENTS))
def test_current_with_unit_mode_doublets(irrep, request, device):
    require(WICK, "current_operators.h5", "meson_operators.h5", "sparse_perambs_ud.hdf5")
    config1 = request.getfixturevalue("config1")
    import torch
    from pytortractor import Hadron, PyCorrTorch

    nev = config1["perambulators"]["Light"]["srcTime0_snkTime0"].shape[-1]
    unit = torch.eye(nev, dtype=torch.complex128, device=device)
    doublets = {f"px0_py0_pz0_ddir0_t{t}": unit for t in range(CURRENT_TIMES)}
    current = Hadron(File_Info_Path=data_path("current_operators.h5"), Hadron_Type="meson_operators",
                     Hadron_Position=(2, 0), Flavor="isovector_du", Momentum=(0, 0, 0), LGIrrep=irrep,
                     Displacement="SS_0")
    source = Hadron(File_Info_Path=data_path("meson_operators.h5"), Hadron_Type="meson_operators",
                    Hadron_Position=(0, 0), Flavor="isovector_du", Momentum=(0, 0, 0), LGIrrep=irrep,
                    Displacement="SS_0")
    values = []
    for t in range(CURRENT_TIMES):
        correlator = quiet(PyCorrTorch, SinkTime=None, current_time=t, SourceTime=0, Hadrons=[current, source],
                           Path_Wicktract=data_path(WICK), Wick_subpath="Jpion_pion")
        values.append(quiet(correlator.TorchTractor, All_Perambulators=config1["perambulators"],
                            ModeDoublets=doublets, ModeTriplets=None, all_SG_perambulators=config1["sparse"]))

    current_terms = operator_terms(data_path("current_operators.h5"), irrep)
    source_terms = operator_terms(data_path("meson_operators.h5"), irrep)
    unit_np = np.eye(nev, dtype=complex)
    expected = [current_by_hand(current_terms, source_terms,
                                sparse_block(data_path("sparse_perambs_ud.hdf5"), 0, t), unit_np)
                for t in range(CURRENT_TIMES)]
    scale = max(abs(v) for v in expected)
    assert scale > 0
    assert_matches(f"J pi ({irrep}) with unit mode doublets", values, expected, 1e-12 * scale)
