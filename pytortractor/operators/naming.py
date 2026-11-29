"""Naming conventions of momenta and displacements in the operator and mode files."""

import numpy as np


def ddir(path, DT_Specifier=None, dlen=None):
    if np.all(path == np.zeros(3)):
        if dlen is None:
            path_final = "ddir0"
        elif dlen == "dlen0" or dlen == 0:
            path_final = "ddir0_dlen0"
        else:
            raise ValueError(
                "Hadron_Info_Converter: For dlen = 0/ dlen = dlen0, the displacement is expected to be zero."
            )
        return path_final
    if DT_Specifier == "Triplet":
        if np.all(path[1:] == np.zeros(2)):
            path_final = f"ddir{path[0]}"
        elif np.all(np.array([path[0], path[2]]) == np.zeros(2)):
            path_final = f"ddir0_{path[1]}_0"
        elif np.all(np.array([path[0], path[1]]) == np.zeros(2)):
            path_final = f"ddir00_{path[2]}"
        else:
            raise ValueError(
                "Current Verson of PyTorTractor can handle displaced triplets only of the form i00, 0i0 or 00i"
            )
        if dlen is not None:
            if isinstance(dlen, int):
                dlen = "dlen" + str(dlen)
            path_final = path_final + "_" + dlen
        return path_final
    elif DT_Specifier == "Doublet":
        if np.all(np.array([path[0], path[2]]) == np.zeros(2)):
            path_final = f"ddir{path[1]}"
        else:
            raise ValueError(
                "Current Verson of PyTorTractor can handle displaced doublets only of the form 0i0"
            )
        if dlen is not None:
            if isinstance(dlen, int):
                dlen = "dlen" + str(dlen)
            path_final = path_final + "_" + dlen
        return path_final


# "0"=>0, "+"=> 1, "-"=>-1, "#"=>2, "="=>-2, "T"=>3, "t"=>-3
mom_map = {0: "0", 1: "+", -1: "-", 2: "#", -2: "=", 3: "T", -3: "t"}


def sgn(x):
    if x > 0:
        return "+"
    elif x < 0:
        return "-"
    else:
        return "0"


def momentum(p_momentum):
    p = list(p_momentum)
    px, py, pz = p
    pab = [np.abs(pi) for pi in p]
    pxa, pya, pza = pab
    p_value = f"px{px}_py{py}_pz{pz}"
    string_value = "mom_ray_"
    if all(pi == 0 for pi in p):
        return {"mom_path": "mom_ray_000", "int_value": p_value}
    if len(set(pab)) == 1:  # three terms are equal
        string_value += f"{sgn(px)}{sgn(py)}{sgn(pz)}"
    elif len(set(pab)) == 2:  # two terms are equal
        if pxa == pya:
            string_value += f"{sgn(px)}{sgn(py)}{mom_map[pz]}"
        elif pxa == pza:
            string_value += f"{sgn(px)}{mom_map[py]}{sgn(pz)}"
        elif pya == pza:
            string_value += f"{mom_map[px]}{sgn(py)}{sgn(pz)}"
    else:  # none of the terms are equal!
        string_value += f"{mom_map[px]}{mom_map[py]}{mom_map[pz]}"
    return {"mom_path": string_value, "int_value": p_value}


def momentumMH(p_momentum):
    p = list(p_momentum)
    px, py, pz = p
    return f"{mom_map[px]}{mom_map[py]}{mom_map[pz]}"
