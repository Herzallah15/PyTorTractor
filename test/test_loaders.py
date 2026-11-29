"""Loaders: HDF5 layout -> torch tensors."""

import numpy as np
import pytest
import torch
from toy import (GAMMA_4, GAMMA_5, compress_triplet, crandom, epsilon_triplet, quiet, write_modes,
                 write_perambulators, write_sparse)

from pytortractor import PyTor_MDoublet, PyTor_MTriplet, PyTor_Perambulator, PyTor_SG_Perambulator, get_best_device
from pytortractor.loaders.modes import (PyTor_MTriplet_Compressed, _sorted_displaced_triples, _sorted_triples,
                                        check_path_MDT, is_SS)
from pytortractor.loaders.perambulators import GridCoordinateConverter, gamma, srcsnk_exchanger

N = 4
GM = GAMMA_5 @ GAMMA_4


def arr(tensor):
    return tensor.resolve_conj().numpy()


def backward_from_forward(p):
    """gamma_5 gamma_4 P^dagger gamma_5 gamma_4 (dagger in spin and eigenvector space)."""
    p_dagger = np.conj(np.transpose(p, (1, 0, 3, 2)))
    return np.einsum("ij,jkab,kl->ilab", GM, p_dagger, GM)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ------------------------------------------------------------------------ perambulators
@pytest.mark.parametrize("flat", [False, True])
def test_perambulator_layout(tmp_path, rng, flat):
    perambs = {(0, 1): crandom(rng, 4, 4, N, N), (1, 0): crandom(rng, 4, 4, N, N)}
    path = str(tmp_path / "p.h5")
    write_perambulators(path, perambs, flat=flat)
    loaded = quiet(PyTor_Perambulator, Path_Perambulator=path, Device="cpu")
    assert set(loaded) == {"srcTime0_snkTime1", "srcTime1_snkTime0"}
    for (t0, t), p in perambs.items():
        tensor = loaded[f"srcTime{t0}_snkTime{t}"]
        assert tensor.shape == (4, 4, N, N) and tensor.dtype == torch.complex128
        np.testing.assert_array_equal(arr(tensor), p)


def test_perambulator_complex64(tmp_path, rng):
    path = str(tmp_path / "p.h5")
    p = crandom(rng, 4, 4, N, N)
    write_perambulators(path, {(0, 0): p})
    loaded = quiet(PyTor_Perambulator, Path_Perambulator=path, Device="cpu", cplx128=False)
    assert loaded["srcTime0_snkTime0"].dtype == torch.complex64
    np.testing.assert_allclose(arr(loaded["srcTime0_snkTime0"]), p, rtol=1e-6)


def test_backward_perambulator_is_reconstructed(tmp_path, rng):
    p = crandom(rng, 4, 4, N, N)
    path = str(tmp_path / "p.h5")
    write_perambulators(path, {(0, 2): p})
    loaded = quiet(PyTor_Perambulator, Path_Perambulator=path, Device="cpu")
    assert set(loaded) == {"srcTime0_snkTime2", "srcTime2_snkTime0"}
    np.testing.assert_allclose(arr(loaded["srcTime2_snkTime0"]), backward_from_forward(p), atol=1e-14)


def test_reconstruction_is_an_involution(tmp_path, rng):
    p = crandom(rng, 4, 4, N, N)
    first, second = str(tmp_path / "a.h5"), str(tmp_path / "b.h5")
    write_perambulators(first, {(0, 2): p})
    backward = arr(quiet(PyTor_Perambulator, Path_Perambulator=first, Device="cpu")["srcTime2_snkTime0"])
    write_perambulators(second, {(2, 0): backward})
    again = arr(quiet(PyTor_Perambulator, Path_Perambulator=second, Device="cpu")["srcTime0_snkTime2"])
    np.testing.assert_allclose(again, p, atol=1e-13)


def test_stored_backward_perambulator_is_not_overwritten(tmp_path, rng):
    perambs = {(0, 2): crandom(rng, 4, 4, N, N), (2, 0): crandom(rng, 4, 4, N, N)}
    path = str(tmp_path / "p.h5")
    write_perambulators(path, perambs)
    loaded = quiet(PyTor_Perambulator, Path_Perambulator=path, Device="cpu")
    np.testing.assert_array_equal(arr(loaded["srcTime2_snkTime0"]), perambs[(2, 0)])


@pytest.mark.parametrize("side", ["source", "sink"])
def test_reconstruction_convention(rng, side):
    """The reconstruction is exact for perambulators P = tau g4 (or g4 tau), where tau is
    the propagator of a gamma_5-hermitian toy Dirac operator, tau(t0 <- t) = g5 tau(t <- t0)^dagger g5."""
    nt, nev = 2, 3
    dim = nt * 4 * nev
    big_g5 = np.kron(np.eye(nt), np.kron(GAMMA_5, np.eye(nev)))
    a = crandom(rng, dim, dim)
    d = 0.5 * (a + big_g5 @ a.conj().T @ big_g5) + 6 * np.eye(dim)
    assert np.allclose(big_g5 @ d.conj().T @ big_g5, d)
    tau = np.linalg.inv(d).reshape(nt, 4, nev, nt, 4, nev)

    def perambulator(t, t0):  # P[s_snk, s_src, a_snk, b_src]
        block = np.transpose(tau[t, :, :, t0, :, :], (0, 2, 1, 3))
        if side == "source":
            return np.einsum("ijab,jk->ikab", block, GAMMA_4)
        return np.einsum("ij,jkab->ikab", GAMMA_4, block)

    np.testing.assert_allclose(backward_from_forward(perambulator(1, 0)), perambulator(0, 1), atol=1e-12)


def test_selected_groups(tmp_path, rng):
    perambs = {(a, b): crandom(rng, 4, 4, N, N) for a in range(3) for b in range(3)}
    path = str(tmp_path / "p.h5")
    write_perambulators(path, perambs)
    loaded = quiet(PyTor_Perambulator, Path_Perambulator=path, Device="cpu", Selected_Groups="srcTime0_snkTime1")
    assert set(loaded) == {"srcTime0_snkTime1", "srcTime1_snkTime0"}
    loaded = quiet(PyTor_Perambulator, Path_Perambulator=path, Device="cpu",
                   Selected_Groups=["srcTime0_snkTime1", "srcTime1_snkTime0", "srcTime2_snkTime2"])
    assert set(loaded) == {"srcTime0_snkTime1", "srcTime1_snkTime0", "srcTime2_snkTime2"}
    np.testing.assert_array_equal(arr(loaded["srcTime1_snkTime0"]), perambs[(1, 0)])


def test_several_files_and_double_reading(tmp_path, rng):
    first, second = str(tmp_path / "a.h5"), str(tmp_path / "b.h5")
    pa, pb = crandom(rng, 4, 4, N, N), crandom(rng, 4, 4, N, N)
    write_perambulators(first, {(0, 1): pa})
    write_perambulators(second, {(0, 2): pb})
    loaded = quiet(PyTor_Perambulator, Path_Perambulator=[first, second], Device="cpu")
    np.testing.assert_array_equal(arr(loaded["srcTime0_snkTime1"]), pa)
    np.testing.assert_array_equal(arr(loaded["srcTime0_snkTime2"]), pb)

    write_perambulators(second, {(0, 1): pb})
    with pytest.raises(ValueError):
        quiet(PyTor_Perambulator, Path_Perambulator=[first, second], Device="cpu")
    loaded = quiet(PyTor_Perambulator, Path_Perambulator=[first, second], Device="cpu", Double_Reading=True)
    np.testing.assert_array_equal(arr(loaded["srcTime0_snkTime1"]), pb)


def test_gamma_matrices():
    g4, g5 = gamma(4, torch.complex128).numpy(), gamma(5, torch.complex128).numpy()
    np.testing.assert_array_equal(g4, GAMMA_4)
    np.testing.assert_array_equal(g5, GAMMA_5)
    np.testing.assert_array_equal(g4 @ g5 + g5 @ g4, np.zeros((4, 4)))
    np.testing.assert_array_equal(g5 @ g5, np.eye(4))


def test_source_sink_exchange_name():
    assert srcsnk_exchanger("srcTime3_snkTime7") == "srcTime7_snkTime3"


# ------------------------------------------------------------------------ mode doublets
@pytest.mark.parametrize("flat", [False, True])
def test_doublet_layout(tmp_path, rng, flat):
    modes = {f"px0_py0_pz{p}_ddir0_t{t}": crandom(rng, N, N) for p in (0, 1) for t in range(3)}
    path = str(tmp_path / "d.h5")
    write_modes(path, "ModeDoubletData", modes, flat=flat)
    loaded = quiet(PyTor_MDoublet, Path_ModeDoublet=path, Device="cpu")
    assert set(loaded) == set(modes)
    for name, m in modes.items():
        np.testing.assert_array_equal(arr(loaded[name]), m)


def test_doublet_selected_groups_and_dlen_names(tmp_path, rng):
    modes = {"px0_py0_pz0_ddir0_dlen0_t0": crandom(rng, N, N), "px0_py0_pz0_ddir1_dlen1_t0": crandom(rng, N, N)}
    path = str(tmp_path / "d.h5")
    write_modes(path, "ModeDoubletData", modes)
    loaded = quiet(PyTor_MDoublet, Path_ModeDoublet=path, Device="cpu", Selected_Groups=list(modes))
    assert set(loaded) == set(modes)
    loaded = quiet(PyTor_MDoublet, Path_ModeDoublet=path, Device="cpu", Selected_Groups="px0_py0_pz0_ddir1_dlen1_t0")
    assert set(loaded) == {"px0_py0_pz0_ddir1_dlen1_t0"}


@pytest.mark.parametrize("option", [True, "px0_py0_pz0_ddir2_t1", ["px0_py0_pz0_ddir2_t1"]])
def test_doublet_identity(tmp_path, rng, option):
    m = crandom(rng, N, N)
    path = str(tmp_path / "d.h5")
    write_modes(path, "ModeDoubletData", {"px0_py0_pz0_ddir2_t1": m, "px0_py0_pz0_ddir0_t1": crandom(rng, N, N)})
    loaded = quiet(PyTor_MDoublet, Path_ModeDoublet=path, Device="cpu", Use_Doublet_Identity=option)
    np.testing.assert_array_equal(arr(loaded["px0_py0_pz0_ddir-2_t1"]), m.conj().T)
    assert "px0_py0_pz0_ddir-0_t1" not in loaded


def test_doublet_identity_disabled(tmp_path, rng):
    path = str(tmp_path / "d.h5")
    write_modes(path, "ModeDoubletData", {"px0_py0_pz0_ddir2_t1": crandom(rng, N, N)})
    loaded = quiet(PyTor_MDoublet, Path_ModeDoublet=path, Device="cpu", Use_Doublet_Identity=False)
    assert set(loaded) == {"px0_py0_pz0_ddir2_t1"}


@pytest.mark.parametrize("name", ["px1_py0_pz0_ddir0_t3", "px0_py0_pz0_ddir0_dlen0_t0", "px0_py-1_pz2_ddir2_dlen1_t5"])
def test_mode_path_check_accepts(name):
    check_path_MDT(name)


@pytest.mark.parametrize("name", ["px0_py0_pz0_ddir1_t0", "px0_py0_pz0_ddir0_dlen1_t0", "px0_py0_pz0_ddir2_dlen0_t0",
                                  "qx0_py0_pz0_ddir0_t0", "px0_py0_pz0_t0", "px0_py0_pz0_ddir0_dlen0_x_t0"])
def test_mode_path_check_rejects(name):
    with pytest.raises(ValueError):
        check_path_MDT(name)


# ------------------------------------------------------------------------ mode triplets
@pytest.mark.parametrize("flat", [False, True])
def test_triplet_layout(tmp_path, rng, flat):
    modes = {f"px0_py0_pz0_ddir0_t{t}": crandom(rng, N, N, N) for t in range(3)}
    path = str(tmp_path / "t.h5")
    write_modes(path, "ModeTripletData", modes, flat=flat)
    loaded = quiet(PyTor_MTriplet, Path_ModeTriplet=path, Device="cpu")
    for name, m in modes.items():
        np.testing.assert_array_equal(arr(loaded[name]), m)


def test_triplet_identity_with_dlen(tmp_path, rng):
    m = crandom(rng, N, N, N)
    path = str(tmp_path / "t.h5")
    write_modes(path, "ModeTripletData", {"px0_py0_pz0_ddir2_dlen1_t0": m})
    loaded = quiet(PyTor_MTriplet, Path_ModeTriplet=path, Device="cpu", Use_Triplet_Identity=True)
    np.testing.assert_array_equal(arr(loaded["px0_py0_pz0_ddir0_2_0_dlen1_t0"]), -np.transpose(m, (1, 0, 2)))
    np.testing.assert_array_equal(arr(loaded["px0_py0_pz0_ddir00_2_dlen1_t0"]), np.transpose(m, (1, 2, 0)))


def test_triplet_identity_type_check(tmp_path, rng):
    path = str(tmp_path / "t.h5")
    write_modes(path, "ModeTripletData", {"px0_py0_pz0_ddir0_t0": crandom(rng, N, N, N)})
    with pytest.raises(TypeError):
        quiet(PyTor_MTriplet, Path_ModeTriplet=path, Device="cpu", Use_Triplet_Identity=3)


def compressed_by_loops(buff, nev, undisplaced):
    """Decompression written as explicit loops."""
    t = np.zeros((nev, nev, nev), dtype=complex)
    k = 0
    if undisplaced:
        for a in range(nev):
            for b in range(a + 1, nev):
                for c in range(b + 1, nev):
                    for (i, j, l), sign in [((a, b, c), 1), ((a, c, b), -1), ((b, c, a), 1), ((b, a, c), -1),
                                            ((c, a, b), 1), ((c, b, a), -1)]:
                        t[i, j, l] = sign * buff[k]
                    k += 1
    else:
        for a in range(nev):
            for b in range(nev):
                for c in range(b + 1, nev):
                    t[a, b, c], t[a, c, b] = buff[k], -buff[k]
                    k += 1
    return t


@pytest.mark.parametrize("nev", [3, 4, 5, 7])
def test_compressed_triplets(tmp_path, rng, nev):
    undisplaced = epsilon_triplet(rng, nev)
    displaced = crandom(rng, nev, nev, nev)
    displaced = displaced - np.transpose(displaced, (0, 2, 1))
    names = {"px0_py0_pz0_ddir0_t0": undisplaced, "px0_py0_pz0_ddir1_t0": displaced}
    path = str(tmp_path / "c.h5")
    write_modes(path, "ModeTripletData", {n: compress_triplet(m, displaced=not is_SS(n)) for n, m in names.items()})
    loaded = quiet(PyTor_MTriplet, Path_ModeTriplet=path, Device="cpu", Compressed=True, nEv=nev)
    for name, m in names.items():
        np.testing.assert_allclose(arr(loaded[name]), m, atol=1e-13)
        buff = compress_triplet(m, displaced=not is_SS(name))
        np.testing.assert_allclose(arr(loaded[name]), compressed_by_loops(buff, nev, is_SS(name)), atol=0)


def test_compressed_triplet_index_order():
    for nev in range(1, 9):
        a, b, c = _sorted_triples(nev)
        expected = [(i, j, k) for i in range(nev) for j in range(i + 1, nev) for k in range(j + 1, nev)]
        assert list(zip(a.tolist(), b.tolist(), c.tolist())) == expected
        a, b, c = _sorted_displaced_triples(nev)
        expected = [(i, j, k) for i in range(nev) for j in range(nev) for k in range(j + 1, nev)]
        assert list(zip(a.tolist(), b.tolist(), c.tolist())) == expected


def test_compressed_triplet_wrong_length(tmp_path, rng):
    path = str(tmp_path / "c.h5")
    write_modes(path, "ModeTripletData", {"px0_py0_pz0_ddir0_t0": crandom(rng, 5)})
    with pytest.raises(ValueError):
        quiet(PyTor_MTriplet_Compressed, Path_ModeTriplet=path, Device="cpu", nEv=4)


def test_compressed_requires_nev(tmp_path):
    with pytest.raises(ValueError):
        PyTor_MTriplet(Path_ModeTriplet=str(tmp_path / "missing.h5"), Compressed=True)


# ------------------------------------------------------------------- sparse-grid data
def test_sparse_grid_loader(tmp_path, rng):
    ngrid, extent, spacing = 8, 8, 4
    offsets = ((1, 2, 3), (0, 0, 1))
    sparse = {(0, 1): crandom(rng, 4, 4, ngrid, 3, N), (1, 1): crandom(rng, 4, 4, ngrid, 3, N)}
    path = str(tmp_path / "s.h5")
    write_sparse(path, sparse, N, spacing, offsets)
    data, meta = quiet(PyTor_SG_Perambulator, Path_Sparse_Grid=path, LatticeExtent=(extent,) * 3, Device="cpu")
    assert meta["Ngrid"] == ngrid
    assert meta["Momentum_offsets"] == list(offsets)
    assert meta["Momentum_onshell"]["Ls"] == (extent,) * 3
    assert len(meta["Momentum_onshell"]["Coordinates"]) == ngrid
    for (t0, tj), p in sparse.items():
        np.testing.assert_array_equal(arr(data[f"srcTime{t0}_snkTime{tj}"]), p)
        expected = np.conj(np.einsum("ij,jngcl,nk->kigcl", GM, p, GM))
        np.testing.assert_allclose(arr(data[f"ex_srcTime{t0}_snkTime{tj}"]), expected, atol=1e-14)


def test_grid_coordinates_when_spacing_squared_is_extent():
    coords = GridCoordinateConverter(64, (16, 16, 16), 4)["Coordinates"]
    expected = [(4 * x, 4 * y, 4 * z) for z in range(4) for y in range(4) for x in range(4)]
    assert [tuple(c) for c in coords] == expected


def test_best_device_cpu():
    assert quiet(get_best_device, use_gpu=False).type == "cpu"
    assert quiet(get_best_device, use_gpu=True, cplx128=True).type in ("cpu", "cuda")
