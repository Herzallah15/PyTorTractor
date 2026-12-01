"""Single-hadron operator with explicit spin / displacement structure.

A ``Hadron`` points to one operator stored in an operator-information file
(``meson_operators.h5`` / ``baryon_operators.h5``).  ``getInfo`` expands it into its
elemental terms: one dictionary per term holding the Dirac index of every quark, the
coefficient and the momentum/displacement label of the mode doublet or triplet.
"""

import copy
from functools import reduce
from itertools import product

import h5py
import numpy as np

from .naming import ddir, momentum

er1 = "In hadron you need to provide the following informations: HadronPosition, OpertorType, Flavor, Momentum, LGIrrep, Displacement"
er2 = "OpertorType must be either meson_operators or baryon_operators"


class Hadron:
    def __init__(
        self,
        File_Info_Path=None,
        Hadron_Type=None,
        Hadron_Position=None,
        Flavor=None,
        Momentum=None,
        LGIrrep=None,
        Displacement=None,
        dlen=None,
        jF=None,
        added_hadron_info=None,
    ):
        self.File_Info_Path = File_Info_Path
        self.Hadron_Type = Hadron_Type
        self.Hadron_Position = Hadron_Position
        self.Flavor = Flavor
        self.Momentum = Momentum
        self.LGIrrep = LGIrrep
        self.Displacement = Displacement
        self.dlen = dlen
        self.added_hadron_info = added_hadron_info
        self.Info = [
            self.Hadron_Type,
            self.Hadron_Position,
            self.Flavor,
            self.Momentum,
            self.Displacement,
            self.dlen,
        ]
        if jF is None:
            self.jF = 1
        else:
            self.jF = jF
        if None in (Hadron_Type, Hadron_Position, Flavor, Momentum, LGIrrep, Displacement):
            raise ValueError(er1)
        if (File_Info_Path, added_hadron_info) == (None, None):
            raise ValueError(er1)
        if Hadron_Type not in ["meson_operators", "baryon_operators"]:
            raise ValueError(er2)

    def getFile_Info_Path(self):
        return self.File_Info_Path

    def getHadron_Type(self):
        return self.Hadron_Type

    def getHadron_Position(self):
        return tuple(self.Hadron_Position)

    def getFlavor(self):
        return self.Flavor

    def getMomentum(self):
        return self.Momentum

    def getMomentum_Path(self, modify=False):
        string_value = momentum(self.Momentum)["mom_path"]
        if modify and string_value in (
            "mom_ray_00#",
            "mom_ray_0#0",
            "mom_ray_#00",
            "mom_ray_00=",
            "mom_ray_0=0",
            "mom_ray_=00",
        ):
            trans = str.maketrans("#=", "+-")
            string_value = string_value.translate(trans)
        return string_value

    def getMomentum_Value(self):
        return momentum(self.Momentum)["int_value"]

    def getGroup(self):
        return self.LGIrrep

    def getDisplacement(self):
        return self.Displacement

    def getDlen(self):
        return self.dlen

    def getInfo_Setup0(self):
        with h5py.File(self.getFile_Info_Path(), "r") as info_container:
            ht = self.getHadron_Type()
            fl, mom = self.getFlavor(), self.getMomentum_Path(modify=True)
            grp, disp = self.getGroup(), self.getDisplacement()
            spin_structure_info = info_container[ht][fl][mom][grp][disp]["ivals"][:]
            N_Combinations = spin_structure_info[0]
            Spin_Displacement_N = spin_structure_info[1]
            spin_structures = spin_structure_info[2:].reshape(N_Combinations, Spin_Displacement_N)
            coefcients_info = info_container[ht][fl][mom][grp][disp]["dvals"][:].reshape(
                N_Combinations, 2
            )
            coefficients = coefcients_info[:, 0] + 1j * coefcients_info[:, 1]
            return coefficients, spin_structures, N_Combinations, Spin_Displacement_N

    def getInfo_Setup(self):
        if self.added_hadron_info is None:
            coefficients, spin_structures, N_Combinations, Spin_Displacement_N = (
                self.getInfo_Setup0()
            )
        else:
            coefficients, spin_structures, N_Combinations, Spin_Displacement_N = (
                self.added_hadron_info
            )
        coefficients = self.jF * coefficients
        return coefficients, spin_structures, N_Combinations, Spin_Displacement_N

    def getInfo(self):
        coefficients, spin_structures, N_Combinations, Spin_Displacement_N = self.getInfo_Setup()
        list_info = []
        Hdrn = self.getHadron_Position()
        for i in range(N_Combinations):
            c_info_i = spin_structures[i]
            q0, q1 = Hdrn + (0,), Hdrn + (1,)
            comb_i = {q0: c_info_i[0], q1: c_info_i[1], Hdrn: {"Factor": coefficients[i]}}
            if Spin_Displacement_N == 6:
                disp_i = ddir(c_info_i[-3:], DT_Specifier="Triplet", dlen=self.dlen)
                q2 = Hdrn + (2,)
                comb_i[q2] = c_info_i[2]
                comb_i[Hdrn]["MomDis"] = {"MT": self.getMomentum_Value() + "_" + disp_i}
            elif Spin_Displacement_N == 5:
                disp_i = ddir(c_info_i[-3:], DT_Specifier="Doublet", dlen=self.dlen)
                comb_i[Hdrn]["MomDis"] = {"MD": self.getMomentum_Value() + "_" + disp_i}
            else:
                raise ValueError("Failed to extract the hadron informations *")
            list_info.append(comb_i)
        return list_info

    def __mul__(self, other):
        from .multi_hadron import ThreeHadron, TwoHadron

        if isinstance(other, (TwoHadron, ThreeHadron)):
            T_Mul = {}
            for i in range(other.getN()):
                hdrn123 = other.getallCombi()[f"combi_{i}"]["Hadrons"] + [self]
                ForFactor = other.getallCombi()[f"combi_{i}"]["Factor"]
                T_Mul[f"combi_{i}"] = {"Hadrons": hdrn123, "Factor": ForFactor}
            return T_Mul
        elif isinstance(other, Hadron):
            return {"combi_0": {"Hadrons": [self, other], "Factor": 1}}
        elif isinstance(other, dict):
            T_Mul = {}
            if not all(i.startswith("combi_") for i in other):
                raise TypeError("Undefined multiplication with a hadron object")
            for i, comb_y in enumerate(other):
                hdrns = [self] + other[comb_y]["Hadrons"]
                FFactor = other[comb_y]["Factor"]
                T_Mul[f"combi_{i}"] = {"Hadrons": hdrns, "Factor": FFactor}
            return T_Mul
        elif isinstance(other, (int, float, complex)):
            return Hadron(
                File_Info_Path=self.File_Info_Path,
                Hadron_Type=self.Hadron_Type,
                Hadron_Position=self.Hadron_Position,
                Flavor=self.Flavor,
                Momentum=self.Momentum,
                LGIrrep=self.LGIrrep,
                Displacement=self.Displacement,
                dlen=self.dlen,
                jF=(self.jF * other),
                added_hadron_info=self.added_hadron_info,
            )

    def __rmul__(self, other):
        from .multi_hadron import ThreeHadron, TwoHadron

        if isinstance(other, (TwoHadron, ThreeHadron, dict, int, float, complex)):
            return self * other
        else:
            raise TypeError("Undefined multiplication with a single-hadron operator")

    def __add__(self, other):
        if isinstance(other, Hadron):
            if self.Info != other.Info:
                raise TypeError("To add two Hadrons, their infos must be equal")
            slf_coefficients, slf_spin_structures, slf_N_Combinations, slf_Spin_Displacement_N = (
                self.getInfo_Setup()
            )
            thr_coefficients, thr_spin_structures, thr_N_Combinations, thr_Spin_Displacement_N = (
                other.getInfo_Setup()
            )
            if slf_Spin_Displacement_N != thr_Spin_Displacement_N:
                raise ValueError("Failed to add two hadrons")
            self_spin = slf_spin_structures.tolist()
            other_spin = thr_spin_structures.tolist()
            self_dict = {tuple(s): c for s, c in zip(slf_spin_structures, slf_coefficients)}
            other_dict = {tuple(s): c for s, c in zip(thr_spin_structures, thr_coefficients)}
            spin_structures = np.array(self_spin + other_spin)
            spin_structures = np.unique(spin_structures, axis=0).tolist()
            coefficients = []
            for spin_combi in spin_structures:
                coeff = 0.0
                if spin_combi in self_spin:
                    coeff += self_dict[tuple(spin_combi)]
                if spin_combi in other_spin:
                    coeff += other_dict[tuple(spin_combi)]
                coefficients.append(coeff)
            coefficients = np.array(coefficients)
            spin_structures = np.array(spin_structures)
            added_hadron_info = (
                coefficients,
                spin_structures,
                len(coefficients),
                slf_Spin_Displacement_N,
            )
            return Hadron(
                File_Info_Path=None,
                Hadron_Type=self.Hadron_Type,
                Hadron_Position=self.Hadron_Position,
                Flavor=self.Flavor,
                Momentum=self.Momentum,
                LGIrrep=self.LGIrrep,
                Displacement=self.Displacement,
                dlen=self.dlen,
                jF=None,
                added_hadron_info=added_hadron_info,
            )


def hadron_info_multiplier(*hadrons):
    hadrons = [hadron.getInfo() for hadron in hadrons]

    def two_map_multiplier(map1, map2):
        final_info_map = copy.deepcopy(map1)
        for info in map2:
            final_info_map[info] = copy.deepcopy(map2[info])
        return final_info_map

    return [reduce(two_map_multiplier, combo) for combo in product(*hadrons)]
