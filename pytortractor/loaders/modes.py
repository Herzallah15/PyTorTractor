"""Loaders for LapH mode doublets (mesons) and mode triplets (baryons).

Every loader returns a dictionary ``{group name: tensor}`` whose keys follow the
naming of the HDF5 files, ``px{i}_py{j}_pz{k}_ddir{d}[_dlen{l}]_t{t}``.
"""

from functools import lru_cache

import h5py
import numpy as np
import torch

from ..logs import get_logger

log = get_logger(__name__)

erp_0 = "Unrecognized path. When including displacement, the path is expected to be of the form px(int)_py(int)_pz(int)_ddir(int)_dlen(int)_t(int)"
erp_1 = "When including displacement, the path is expected to be of the form px(int)_py(int)_pz(int)_ddir0_dlen0_t(int)"
erp_2 = "Unrecognized path. The path is expected to be px(int)_py(int)_pz(int)_ddir0_t(int)"
erp_3 = "For unspecified dlen or dlen = 0, the displacement is expected to be zero/ For ddir0 dlen is expected to be dlen0 or None"
erp_4 = "For non-zero displacement, ddlen is expected to be non-zero"


# path = "pxI_pyJ_pzK_ddirT_(dlenM_)tU"
def check_path_MDT(path):
    path_sp = path.split("_")
    # path_sp = ['pxI', 'pyJ', 'pzK', 'ddirT', ('dlenM'), 'tU']
    if len(path_sp) == 6:
        correct_path = (
            path_sp[0][:2]
            + path_sp[1][:2]
            + path_sp[2][:2]
            + path_sp[3][:4]
            + path_sp[4][:4]
            + path_sp[5][0]
        )
        if correct_path != "pxpypzddirdlent":
            raise ValueError(path, ". ", erp_0)
        if (path_sp[3][4:] == "0") and (not path_sp[4][4:] == "0"):
            raise ValueError(erp_3)
        if (path_sp[3][4:] != "0") and (path_sp[4][4:] == "0"):
            raise ValueError(path, ". ", erp_4)
    elif len(path_sp) == 5:
        correct_path = (
            path_sp[0][:2] + path_sp[1][:2] + path_sp[2][:2] + path_sp[3][:4] + path_sp[4][0]
        )
        if correct_path != "pxpypzddirt":
            raise ValueError(path, ". ", erp_2)
        if path_sp[3][4:] != "0":
            raise ValueError(path, ". ", erp_3)
    else:
        raise ValueError("Unrecognized path")


def PyTor_MDoublet(
    Path_ModeDoublet=None,
    Device=None,
    cplx128=True,
    Selected_Groups=None,
    Use_Doublet_Identity=None,
    verbose=False,
):
    if cplx128:
        data_type = torch.complex128
    else:
        data_type = torch.complex64
    MD_SuperTensor_Dict = {}
    with h5py.File(Path_ModeDoublet, "r") as yunus:
        yunus1 = yunus["/ModeDoubletData"]
        if Selected_Groups is not None:
            if isinstance(Selected_Groups, str):
                selected_pathes = [Selected_Groups]
            else:
                selected_pathes = Selected_Groups
        else:
            selected_pathes = [group for group in yunus1]
        if any(group.split("_")[4].startswith("dlen") for group in selected_pathes):
            test_the_path = [check_path_MDT(test_path) for test_path in selected_pathes]
            del test_the_path
        for i, group in enumerate(selected_pathes):
            if i == 0:
                if yunus1[group]["re"].ndim == 1:
                    N = int(np.sqrt(yunus1[group]["re"][:].shape[0]))
                    resp = True
                elif yunus1[group]["re"].ndim == 2:
                    N = yunus1[group]["re"][:].shape[0]
                    resp = False
                else:
                    raise ValueError("Failed to read the ModeDoublets")
            if resp:
                MD_SuperTensor_Dict[group] = (
                    torch.complex(
                        torch.from_numpy(yunus1[group]["re"][:]).reshape(N, N),
                        torch.from_numpy(yunus1[group]["im"][:]).reshape(N, N),
                    )
                    .to(dtype=data_type)
                    .to(Device)
                )
            else:
                MD_SuperTensor_Dict[group] = (
                    torch.complex(
                        torch.from_numpy(yunus1[group]["re"][:]),
                        torch.from_numpy(yunus1[group]["im"][:]),
                    )
                    .to(dtype=data_type)
                    .to(Device)
                )
    if Use_Doublet_Identity is not None:
        if isinstance(Use_Doublet_Identity, bool):
            if Use_Doublet_Identity:
                re_construct_group = [group for group in MD_SuperTensor_Dict]
            else:
                log.info("MD_Tensor has been successfully constructed")
                return MD_SuperTensor_Dict
        elif isinstance(Use_Doublet_Identity, str):
            re_construct_group = [Use_Doublet_Identity]
        elif isinstance(Use_Doublet_Identity, (set, list, tuple)):
            re_construct_group = list(Use_Doublet_Identity)
        for group in re_construct_group:
            use_on = group.split("_")[3].split("ddir")[1]
            if (use_on != "0") and (int(use_on) > 0):
                displacement_mq = (
                    group.split("ddir")[0] + "ddir-" + use_on + "_" + group.split("_")[-1]
                )
                MD_SuperTensor_Dict[displacement_mq] = MD_SuperTensor_Dict[group].conj().T
                if verbose:
                    print(f"The group {displacement_mq} has been constructed from {group}")
    log.info("MD_Tensor has been successfully constructed")
    return MD_SuperTensor_Dict


@lru_cache(maxsize=4)
def _sorted_triples(nEv):
    """Index arrays of all ``a < b < c`` below ``nEv`` in lexicographic order.

    This is the order in which the independent elements of a totally antisymmetric
    (undisplaced) mode triplet are stored in the compressed files.
    """
    b_all, c_all = np.triu_indices(nEv, k=1)  # all b < c, lexicographic
    a_parts = [np.empty(0, dtype=np.int64)]
    b_parts = [np.empty(0, dtype=np.int64)]
    c_parts = [np.empty(0, dtype=np.int64)]
    for a in range(nEv):
        start = np.searchsorted(b_all, a, side="right")  # first pair with b > a
        a_parts.append(np.full(len(b_all) - start, a, dtype=np.int64))
        b_parts.append(b_all[start:].astype(np.int64))
        c_parts.append(c_all[start:].astype(np.int64))
    return np.concatenate(a_parts), np.concatenate(b_parts), np.concatenate(c_parts)


@lru_cache(maxsize=4)
def _sorted_displaced_triples(nEv):
    """Index arrays of all ``(a, b < c)`` below ``nEv`` with ``a`` running slowest.

    This is the storage order of a displaced mode triplet, which is antisymmetric in
    its last two indices only.
    """
    b_all, c_all = np.triu_indices(nEv, k=1)  # all b < c, lexicographic
    n_pairs = len(b_all)
    a = np.repeat(np.arange(nEv, dtype=np.int64), n_pairs)
    b = np.tile(b_all.astype(np.int64), nEv)
    c = np.tile(c_all.astype(np.int64), nEv)
    return a, b, c


def _apply_triplet_identity(MT_SuperTensor_Dict, Use_Triplet_Identity, verbose):
    """Construct the triplets displaced on quark 2 / quark 3 from those displaced on quark 1."""
    if Use_Triplet_Identity is not None:
        if isinstance(Use_Triplet_Identity, bool):
            if Use_Triplet_Identity:
                re_construct_group = [group for group in MT_SuperTensor_Dict]
            else:
                log.info("MT_Tensor has been successfully constructed")
                return MT_SuperTensor_Dict
        elif isinstance(Use_Triplet_Identity, str):
            re_construct_group = [Use_Triplet_Identity]
        elif isinstance(Use_Triplet_Identity, (set, list, tuple)):
            re_construct_group = list(Use_Triplet_Identity)
        for group in re_construct_group:
            if group.split("_")[3].split("ddir")[1] != "0":
                if group.split("_")[-2][:4] == "dlen":
                    dln = group.split("_")[-2]
                else:
                    dln = ""
                displacement_q2 = (
                    group.split("ddir")[0]
                    + "ddir0_"
                    + group.split("_")[3].split("ddir")[1]
                    + "_0_"
                    + dln
                    + "_"
                    + group.split("_")[-1]
                )
                displacement_q3 = (
                    group.split("ddir")[0]
                    + "ddir00_"
                    + group.split("_")[3].split("ddir")[1]
                    + "_"
                    + dln
                    + "_"
                    + group.split("_")[-1]
                )
                MT_SuperTensor_Dict[displacement_q2] = -1 * MT_SuperTensor_Dict[group].permute(
                    1, 0, 2
                )
                MT_SuperTensor_Dict[displacement_q3] = torch.einsum(
                    "kij->ijk", MT_SuperTensor_Dict[group]
                )
                if verbose:
                    print(
                        f"The groups {displacement_q2} and {displacement_q3} have been constructed from {group}"
                    )
    log.info("MT_Tensor has been successfully constructed")
    return MT_SuperTensor_Dict


def PyTor_MTriplet_Full(
    Path_ModeTriplet=None,
    Device=None,
    cplx128=True,
    Selected_Groups=None,
    Use_Triplet_Identity=None,
    verbose=False,
):
    if cplx128:
        data_type = torch.complex128
    else:
        data_type = torch.complex64
    if (Use_Triplet_Identity is not None) and not isinstance(
        Use_Triplet_Identity, (bool, str, set, list, tuple)
    ):
        raise TypeError(
            f"The argument Use_Triplet_Identity can be either bool, str, set, list or tuple!"
        )
    MT_SuperTensor_Dict = {}
    with h5py.File(Path_ModeTriplet, "r") as yunus:
        yunus1 = yunus["/ModeTripletData"]
        if Selected_Groups is not None:
            if isinstance(Selected_Groups, str):
                selected_pathes = [Selected_Groups]
            else:
                selected_pathes = Selected_Groups
        else:
            selected_pathes = [group for group in yunus1]
        if any(group.split("_")[4].startswith("dlen") for group in selected_pathes):
            test_the_path = [check_path_MDT(test_path) for test_path in selected_pathes]
            del test_the_path
        for i, group in enumerate(selected_pathes):
            if i == 0:
                if yunus1[group]["re"].ndim == 1:
                    N = int(np.cbrt(yunus1[group]["re"][:].shape[0]))
                    resp = True
                elif yunus1[group]["re"].ndim == 3:
                    N = yunus1[group]["re"][:].shape[0]
                    resp = False
                else:
                    raise ValueError("Failed to read the ModeDoublets")
            if resp:
                MT_SuperTensor_Dict[group] = (
                    torch.complex(
                        torch.from_numpy(yunus1[group]["re"][:]).reshape(N, N, N),
                        torch.from_numpy(yunus1[group]["im"][:]).reshape(N, N, N),
                    )
                    .to(dtype=data_type)
                    .to(Device)
                )
            else:
                MT_SuperTensor_Dict[group] = (
                    torch.complex(
                        torch.from_numpy(yunus1[group]["re"][:]),
                        torch.from_numpy(yunus1[group]["im"][:]),
                    )
                    .to(dtype=data_type)
                    .to(Device)
                )
    return _apply_triplet_identity(MT_SuperTensor_Dict, Use_Triplet_Identity, verbose)


def is_SS(group):
    return group.split("_")[3][4:] == "0"


def PyTor_MTriplet_Compressed(
    Path_ModeTriplet=None,
    Device=None,
    cplx128=True,
    Selected_Groups=None,
    Use_Triplet_Identity=None,
    verbose=False,
    nEv=None,
):
    if cplx128:
        data_type = torch.complex128
    else:
        data_type = torch.complex64
    if (Use_Triplet_Identity is not None) and not isinstance(
        Use_Triplet_Identity, (bool, str, set, list, tuple)
    ):
        raise TypeError(
            f"The argument Use_Triplet_Identity can be either bool, str, set, list or tuple!"
        )
    MT_SuperTensor_Dict = {}
    with h5py.File(Path_ModeTriplet, "r") as yunus:
        yunus1 = yunus["/ModeTripletData"]
        if Selected_Groups is not None:
            if isinstance(Selected_Groups, str):
                selected_pathes = [Selected_Groups]
            else:
                selected_pathes = Selected_Groups
        else:
            selected_pathes = [group for group in yunus1]
        if any(group.split("_")[4].startswith("dlen") for group in selected_pathes):
            test_the_path = [check_path_MDT(test_path) for test_path in selected_pathes]
            del test_the_path
        index_tensors = {}
        for i, group in enumerate(selected_pathes):
            if i == 0:
                if yunus1[group]["re"].ndim != 1:
                    raise ValueError("Failed to read the ModeDoublets")

            regenerated_Triplet = torch.zeros((nEv, nEv, nEv), dtype=data_type, device=Device)
            buff = (
                torch.complex(
                    torch.from_numpy(yunus1[group]["re"][:]),
                    torch.from_numpy(yunus1[group]["im"][:]),
                )
                .to(dtype=data_type)
                .to(Device)
            )
            minus_buff = -buff
            if is_SS(group):
                expected_len = nEv * (nEv - 1) * (nEv - 2) // 6
                if expected_len != len(buff):
                    raise ValueError("Failed to converte the compressed MT")
                if "SS" not in index_tensors:
                    index_tensors["SS"] = [
                        torch.as_tensor(index, device=Device) for index in _sorted_triples(nEv)
                    ]
                aEv, bEv, cEv = index_tensors["SS"]
                # Assign all antisymmetric permutations
                regenerated_Triplet[aEv, bEv, cEv] = buff
                regenerated_Triplet[aEv, cEv, bEv] = minus_buff
                regenerated_Triplet[bEv, cEv, aEv] = buff
                regenerated_Triplet[bEv, aEv, cEv] = minus_buff
                regenerated_Triplet[cEv, aEv, bEv] = buff
                regenerated_Triplet[cEv, bEv, aEv] = minus_buff
            else:
                expected_len = nEv * nEv * (nEv - 1) // 2
                if expected_len != len(buff):
                    raise ValueError("Failed to converte the compressed MT")
                if "displaced" not in index_tensors:
                    index_tensors["displaced"] = [
                        torch.as_tensor(index, device=Device)
                        for index in _sorted_displaced_triples(nEv)
                    ]
                aEv, bEv, cEv = index_tensors["displaced"]
                regenerated_Triplet[aEv, bEv, cEv] = buff
                regenerated_Triplet[aEv, cEv, bEv] = minus_buff
            MT_SuperTensor_Dict[group] = regenerated_Triplet
    return _apply_triplet_identity(MT_SuperTensor_Dict, Use_Triplet_Identity, verbose)


def PyTor_MTriplet(
    Path_ModeTriplet=None,
    Device=None,
    cplx128=True,
    Selected_Groups=None,
    Use_Triplet_Identity=None,
    verbose=False,
    Compressed=False,
    nEv=None,
):
    if not Compressed:
        return PyTor_MTriplet_Full(
            Path_ModeTriplet=Path_ModeTriplet,
            Device=Device,
            cplx128=cplx128,
            Selected_Groups=Selected_Groups,
            Use_Triplet_Identity=Use_Triplet_Identity,
            verbose=verbose,
        )
    else:
        if nEv is None:
            raise ValueError("For compressed MT you need to specify nEv")
        return PyTor_MTriplet_Compressed(
            Path_ModeTriplet=Path_ModeTriplet,
            Device=Device,
            cplx128=cplx128,
            Selected_Groups=Selected_Groups,
            Use_Triplet_Identity=Use_Triplet_Identity,
            verbose=verbose,
            nEv=nEv,
        )
