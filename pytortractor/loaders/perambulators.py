"""Loaders for LapH perambulators and sparse-grid perambulators (HDF5 -> torch).

Perambulator tensors have the layout ``P[snk spin, src spin, snk eigvec, src eigvec]``
and are stored in a dictionary keyed by ``'srcTime{t0}_snkTime{t}'``.  The backward
propagator is obtained from gamma_5-hermiticity when it is not stored in the file.
"""

import re

import h5py
import numpy as np
import torch


def srcsnk_exchanger(group):
    parts = group.split("_")
    srctime = parts[0].replace("srcTime", "")
    snktime = parts[1].replace("snkTime", "")
    return f"srcTime{snktime}_snkTime{srctime}"


def gamma(i, datatype):
    if i == 5:
        gamma5 = torch.tensor(
            [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=datatype
        )
        return gamma5
    elif i == 4:
        gamma4 = torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]], dtype=datatype
        )
        return gamma4


def PyTor_Perambulator(
    Path_Perambulator=None,
    Device=None,
    Double_Reading=False,
    Selected_Groups=None,
    cplx128=True,
    verbose=False,
):
    if cplx128:
        data_type = torch.complex128
    else:
        data_type = torch.complex64
    P_SuperTenspr_Dict = {}
    seen_gropus = set()
    if isinstance(Path_Perambulator, str):
        Path_All_Perambulators = [Path_Perambulator]
    else:
        Path_All_Perambulators = Path_Perambulator
    for One_Path_Perambulator in Path_All_Perambulators:
        with h5py.File(One_Path_Perambulator, "r") as yunus:
            yunus01 = yunus[f"/PerambulatorData"]
            if Selected_Groups is not None:
                if isinstance(Selected_Groups, str):
                    selected_pathes = [Selected_Groups]
                else:
                    selected_pathes = Selected_Groups
            else:
                selected_pathes = [group for group in yunus01]
            for t_c, srcTime_snkTime_group in enumerate(selected_pathes):
                if srcTime_snkTime_group in seen_gropus and not Double_Reading:
                    print(
                        f"The group {srcTime_snkTime_group} appears more than one time! Add Double_Reading = True"
                    )
                    print(
                        "or provide Path_Perambulator that contain only unique groups of srcTime_snkTime"
                    )
                    raise ValueError("Error in reading data from Path_Perambulator")
                else:
                    seen_gropus.add(srcTime_snkTime_group)
                yunus1 = yunus01[f"{srcTime_snkTime_group}"]
                if t_c == 0:
                    if yunus1["srcSpin1"]["snkSpin1"]["re"].ndim == 1:
                        N = int(np.sqrt(yunus1["srcSpin1"]["snkSpin1"]["re"].shape[0]))
                        resp = True
                    elif yunus1["srcSpin1"]["snkSpin1"]["re"].ndim == 2:
                        N = yunus1["srcSpin1"]["snkSpin1"]["re"].shape[0]
                        resp = False
                    else:
                        raise ValueError("Failed to read Perambulators!")
                P_SuperTensor = torch.zeros((4, 4, N, N), dtype=data_type)
                for i in range(4):
                    for j in range(4):
                        if resp:
                            P_SuperTensor[i, j, :, :] = torch.complex(
                                torch.from_numpy(
                                    yunus1["srcSpin" + str(j + 1)]["snkSpin" + str(i + 1)]["re"][:]
                                ).reshape(N, N),
                                torch.from_numpy(
                                    yunus1["srcSpin" + str(j + 1)]["snkSpin" + str(i + 1)]["im"][:]
                                ).reshape(N, N),
                            )
                        else:
                            P_SuperTensor[i, j, :, :] = torch.complex(
                                torch.from_numpy(
                                    yunus1["srcSpin" + str(j + 1)]["snkSpin" + str(i + 1)]["re"][:]
                                ),
                                torch.from_numpy(
                                    yunus1["srcSpin" + str(j + 1)]["snkSpin" + str(i + 1)]["im"][:]
                                ),
                            )
                P_SuperTenspr_Dict[srcTime_snkTime_group] = P_SuperTensor.to(Device)
            for srcTime_snkTime_group in seen_gropus:
                ex_srcsnk = srcsnk_exchanger(srcTime_snkTime_group)
                if ex_srcsnk not in seen_gropus:
                    g5 = gamma(5, data_type).to(Device)
                    g4 = gamma(4, data_type).to(Device)
                    gM = torch.matmul(g5, g4)
                    P_SuperTenspr_Dict[ex_srcsnk] = torch.einsum(
                        "ij,jnlm,nk->kiml", gM, P_SuperTenspr_Dict[srcTime_snkTime_group], gM
                    ).conj()
                    if verbose:
                        print(
                            f" Perambulator for {ex_srcsnk} has been constructed using infos about {srcTime_snkTime_group}!"
                        )
    print(r"Perambulator_Tensor has been successfully constructed")
    return P_SuperTenspr_Dict


def GridCoordinateConverter(NGrid, LatticeExtent, GridSpacing):
    coordinates = []
    lx, ly, lz = (
        LatticeExtent[0] / GridSpacing,
        LatticeExtent[1] / GridSpacing,
        LatticeExtent[2] / GridSpacing,
    )
    for r in range(NGrid):
        B = r // lx
        z = B // ly
        y = B - z * ly
        x = r - (z * ly + y) * lx
        coordinates.append((x * lx, y * ly, z * lz))
    return {
        "Coordinates": coordinates,
        "Ls": (LatticeExtent[0], LatticeExtent[1], LatticeExtent[2]),
    }


def PyTor_SG_Perambulator(
    Path_Sparse_Grid=None,
    LatticeExtent=None,
    Device=None,
    Double_Reading=False,
    cplx128=True,
    vebose=False,
):
    if cplx128:
        data_type = torch.complex128
    else:
        data_type = torch.complex64
    P_SuperTenspr_Dict = {}
    seen_gropus = set()
    if isinstance(Path_Sparse_Grid, str):
        Path_All_Sparse_Grid = [Path_Sparse_Grid]
    else:
        Path_All_Sparse_Grid = Path_Sparse_Grid
    for One_Path_Perambulator in Path_All_Sparse_Grid:
        with h5py.File(One_Path_Perambulator, "r") as yunus:
            yunus01 = yunus[f"/PerambulatorSparseGridData"]
            Yns = yunus01.attrs["Header"]
            Nev = int(Yns.split("<NumberLaphEigvecs>")[1].split("</NumberLaphEigvecs>")[0])
            grd = float(Yns.split("<GridSpacing>")[1].split("</GridSpacing>")[0])
            Ncolor = 3
            offsets_str = re.search(
                r"<Offsets>(.*?)</Offsets>", Yns.decode() if isinstance(Yns, bytes) else Yns
            ).group(1)
            numbers = list(map(int, offsets_str.split()))
            offsets = [
                (numbers[i], numbers[i + 1], numbers[i + 2]) for i in range(0, len(numbers), 3)
            ]
            for t_c, srcTime_snkTime_group in enumerate(yunus01):
                if srcTime_snkTime_group in seen_gropus and not Double_Reading:
                    print(
                        f"The group {srcTime_snkTime_group} appears more than one time! Add Double_Reading = True"
                    )
                    print(
                        "or provide Path_Perambulator that contain only unique groups of srcTime_snkTime"
                    )
                    raise ValueError("Error in reading data from Path_Perambulator")
                else:
                    seen_gropus.add(srcTime_snkTime_group)
                yunus1 = yunus01[f"{srcTime_snkTime_group}"]
                if yunus1["srcSpin1"]["snkSpin1"]["re"].ndim != 1:
                    raise ValueError("Failed to read Spars_Grid_Perambulators!")
                Total_Length = yunus1["srcSpin1"]["snkSpin1"]["re"].shape[0]
                Ngrid = int(Total_Length / (Nev * Ncolor))
                P_SuperTensor = torch.zeros((4, 4, Ngrid, Ncolor, Nev), dtype=data_type)
                for i in range(4):
                    for j in range(4):
                        P_SuperTensor[i, j, :, :, :] = torch.complex(
                            torch.from_numpy(
                                yunus1["srcSpin" + str(j + 1)]["snkSpin" + str(i + 1)]["re"][:]
                            ).reshape(Ngrid, Ncolor, Nev),
                            torch.from_numpy(
                                yunus1["srcSpin" + str(j + 1)]["snkSpin" + str(i + 1)]["im"][:]
                            ).reshape(Ngrid, Ncolor, Nev),
                        )
                P_SuperTenspr_Dict[srcTime_snkTime_group] = P_SuperTensor.to(Device)
            for srcTime_snkTime_group in seen_gropus:
                ex_srcsnk = "ex_" + srcTime_snkTime_group
                # ex_srcsnk = srcsnk_exchanger(srcTime_snkTime_group)
                # if ex_srcsnk in seen_gropus:
                #    continue
                g5 = gamma(5, data_type).to(Device)
                g4 = gamma(4, data_type).to(Device)
                gM = torch.matmul(g5, g4)
                P_SuperTenspr_Dict[ex_srcsnk] = torch.einsum(
                    "ij,jngcl,nk->kigcl", gM, P_SuperTenspr_Dict[srcTime_snkTime_group], gM
                ).conj()
                if vebose:
                    print(
                        f" SG_Perambulator for {ex_srcsnk} has been constructed using infos about {srcTime_snkTime_group}!"
                    )
    print(r"SG_Perambulator_Tensor has been successfully constructed")
    coordinate_informations = GridCoordinateConverter(Ngrid, LatticeExtent, grd)
    return P_SuperTenspr_Dict, {
        "Momentum_offsets": offsets,
        "Momentum_onshell": coordinate_informations,
        "Ngrid": Ngrid,
    }
