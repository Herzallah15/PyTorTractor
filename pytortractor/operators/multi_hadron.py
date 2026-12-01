"""Two- and three-hadron operators.

A ``TwoHadron`` / ``ThreeHadron`` is a linear combination of products of single-hadron
operators, read from ``meson_meson_operators.h5``, ``meson_baryon_operators.h5``, ...
Multiplying hadron operators of the different time slices with ``*`` yields the map

    {'combi_0': {'Hadrons': [...], 'Factor': c_0}, 'combi_1': {...}, ...}

that ``PyCorrTorch`` sums over.
"""

import os

import h5py

from ..logs import get_logger
from .hadron import Hadron
from .naming import momentum, momentumMH

log = get_logger(__name__)


def _flavor_specify(strngnss, hdrn_flvr):
    if strngnss == 1:
        ff = 1 if hdrn_flvr == "kaon_su" else -1
        Siwtch = False if hdrn_flvr == "kaon_su" else True
    elif strngnss == -1:
        ff = 1 if hdrn_flvr == "antikaon_ds" else -1
        Siwtch = False if hdrn_flvr == "antikaon_ds" else True
    elif strngnss == 0:
        ff = 1
        Siwtch = False
    else:
        raise ValueError("Strangeness can be either 1, -1 or 0")
    return Siwtch, ff


_TABLES = {}
_TABLES_MAXSIZE = 1024


def _read_operator_table(file_info_path, operator_path, position):
    """Coefficients and single-hadron content of one multi-hadron operator.

    Returns ``(N, coefficients, rows)``: the number of terms, their complex
    coefficients (conjugated for an operator on the source time slice) and one
    integer row per term describing the single-hadron operators of that term.

    Scripts typically build the same operator again for every pair of time slices,
    so the table is read only once per (unchanged) file and operator. Every caller
    receives its own copy of the arrays.
    """
    try:
        status = os.stat(file_info_path)
        key = (
            os.path.abspath(file_info_path),
            status.st_mtime_ns,
            status.st_size,
            operator_path,
            position,
        )
    except (OSError, TypeError, ValueError):
        key = None
    if key is not None and key in _TABLES:
        N, Numerical_Coefficients, Hadron_TotalCombi = _TABLES[key]
        return N, Numerical_Coefficients.copy(), Hadron_TotalCombi.copy()
    N, Numerical_Coefficients, Hadron_TotalCombi = _read_operator_table_from_file(
        file_info_path, operator_path, position
    )
    if key is not None:
        if len(_TABLES) >= _TABLES_MAXSIZE:
            _TABLES.clear()
        _TABLES[key] = (N, Numerical_Coefficients.copy(), Hadron_TotalCombi.copy())
    return N, Numerical_Coefficients, Hadron_TotalCombi


def _read_operator_table_from_file(file_info_path, operator_path, position):
    with h5py.File(file_info_path, "r") as yunus0:
        if operator_path not in yunus0:
            raise KeyError(f"The path {operator_path} is not found in {file_info_path}")
        yunus = yunus0[operator_path]
        N = yunus["ivals"][:][0]  # Number of vertical   combinations
        M = yunus["ivals"][:][1]  # Number of horizontal combinations
        Numerical_Coefficients = yunus["dvals"][:].reshape(N, 2)
        Numerical_Coefficients = Numerical_Coefficients[:, 0] + 1j * Numerical_Coefficients[:, 1]
        if position == 0:
            Numerical_Coefficients = Numerical_Coefficients.conj()
        Hadron_TotalCombi = yunus["ivals"][2:][:].reshape(N, M)
    return N, Numerical_Coefficients, Hadron_TotalCombi


def _meson_pair(hadron1, hadron2, row):
    """The two mesons of one term of a multi-hadron operator.

    For operators with strangeness the operator file may list the two mesons in
    the opposite order; in that case their roles are exchanged and the term picks
    up the sign returned as ``extra_factor``.
    """
    H1_Flavor = hadron1.getFlavor()
    H2_Flavor = hadron2.getFlavor()
    h1_group_Info = _flavor_specify(row[3], H1_Flavor)
    h2_group_Info = _flavor_specify(row[8], H2_Flavor)
    extra_factor = _flavor_specify(row[3], H1_Flavor)[1]
    if (not h1_group_Info[0]) and (not h2_group_Info[0]):
        H1_Momentum = tuple(row[0:3].tolist())
        H1_Group = hadron1.getGroup() + "_" + str(row[4])
        H1_Dis = hadron1.getDisplacement()
        H1_dlen = hadron1.getDlen()
        H2_Momentum = tuple(row[5:8].tolist())
        H2_Group = hadron2.getGroup() + "_" + str(row[9])
        H2_Dis = hadron2.getDisplacement()
        H2_dlen = hadron2.getDlen()
    elif h1_group_Info[0] and h2_group_Info[0]:
        H2_Momentum = tuple(row[0:3].tolist())
        H2_Group = hadron1.getGroup() + "_" + str(row[4])
        H2_Dis = hadron1.getDisplacement()
        H2_dlen = hadron1.getDlen()
        H1_Momentum = tuple(row[5:8].tolist())
        H1_Group = hadron2.getGroup() + "_" + str(row[9])
        H1_Dis = hadron2.getDisplacement()
        H1_dlen = hadron2.getDlen()
    else:
        raise ValueError("2Hhadron_Reader failed to extract hadorn combinations")
    hdrn1 = Hadron(
        File_Info_Path=hadron1.getFile_Info_Path(),
        Hadron_Type=hadron1.getHadron_Type(),
        Hadron_Position=hadron1.getHadron_Position(),
        Flavor=H1_Flavor,
        Momentum=H1_Momentum,
        LGIrrep=H1_Group,
        Displacement=H1_Dis,
        dlen=H1_dlen,
    )
    hdrn2 = Hadron(
        File_Info_Path=hadron2.getFile_Info_Path(),
        Hadron_Type=hadron2.getHadron_Type(),
        Hadron_Position=hadron2.getHadron_Position(),
        Flavor=H2_Flavor,
        Momentum=H2_Momentum,
        LGIrrep=H2_Group,
        Displacement=H2_Dis,
        dlen=H2_dlen,
    )
    return hdrn1, hdrn2, extra_factor


class TwoHadron:
    def __init__(
        self,
        File_Info_Path=None,
        Total_Momentum=None,
        LGIrrep=None,
        Hadron1=None,
        Hadron2=None,
        OpNum=None,
        strangeness=None,
    ):
        self.File_Info_Path = File_Info_Path
        self.Total_Momentum = Total_Momentum
        self.LGIrrep = LGIrrep
        self.Hadron1 = Hadron1
        self.Hadron2 = Hadron2
        self.strangeness = strangeness
        if self.Hadron1.getHadron_Position()[0] != self.Hadron2.getHadron_Position()[0]:
            raise ValueError("Both of the hadrons must be on the same time slice!")
        if self.Hadron1.getHadron_Position()[0] not in [0, 1]:
            raise ValueError("Hadron operator must be either on sink or source")
        self.Position = self.Hadron1.getHadron_Position()[0]
        self.OpNum = OpNum
        if OpNum is None:
            self.OpNum = "0"
        else:
            if isinstance(OpNum, (int, float)):
                self.OpNum = str(OpNum)
            else:
                self.OpNum = OpNum
        if (self.Hadron1.getHadron_Type() == "meson_operators") and (
            self.Hadron2.getHadron_Type() == "baryon_operators"
        ):
            twohadron_type = "MesonBaryon"
        elif (self.Hadron1.getHadron_Type() == "baryon_operators") and (
            self.Hadron2.getHadron_Type() == "baryon_operators"
        ):
            twohadron_type = "BaryonBaryon"
        elif (self.Hadron1.getHadron_Type() == "meson_operators") and (
            self.Hadron2.getHadron_Type() == "meson_operators"
        ):
            twohadron_type = "MesonMeson"
        else:
            raise ValueError(
                "Unrecognized type of two-hadron operators. You can have MesonBaryon, BaryonBaryon or MesonMeson"
            )
        if twohadron_type in ["MesonBaryon", "BaryonBaryon"]:
            Hierarchy_0 = (
                self.Hadron1.getHadron_Type().split("_")[0]
                + "_"
                + self.Hadron2.getHadron_Type().split("_")[0]
                + "_operators"
            )
            Hierarchy_1 = momentum(self.Total_Momentum)["mom_path"]
            Hierarchy_2 = self.LGIrrep
            Hierarchy_3 = (
                momentumMH(self.Hadron1.getMomentum()) + "_" + self.Hadron1.getGroup() + "_"
            )
            Hierarchy_3 += (
                momentumMH(self.Hadron2.getMomentum())
                + "_"
                + self.Hadron2.getGroup()
                + "_"
                + self.OpNum
            )
            self.two_H_path = (
                "/" + Hierarchy_0 + "/" + Hierarchy_1 + "/" + Hierarchy_2 + "/" + Hierarchy_3
            )
            log.info(f"Path of the two hadron operator: {self.two_H_path}")
            self.N, self.Numerical_Coefficients, self.Hadron_TotalCombi = _read_operator_table(
                self.File_Info_Path, self.two_H_path, self.Position
            )
            T = {}
            for i in range(self.N):
                H1_Momentum = tuple(self.Hadron_TotalCombi[i][0:3].tolist())
                H1_Group = self.Hadron1.getGroup() + "_" + str(self.Hadron_TotalCombi[i][3])

                H2_Momentum = tuple(self.Hadron_TotalCombi[i][4:7].tolist())
                H2_Group = self.Hadron2.getGroup() + "_" + str(self.Hadron_TotalCombi[i][7])

                hdrn1 = Hadron(
                    File_Info_Path=self.Hadron1.getFile_Info_Path(),
                    Hadron_Type=self.Hadron1.getHadron_Type(),
                    Hadron_Position=self.Hadron1.getHadron_Position(),
                    Flavor=self.Hadron1.getFlavor(),
                    Momentum=H1_Momentum,
                    LGIrrep=H1_Group,
                    Displacement=self.Hadron1.getDisplacement(),
                    dlen=self.Hadron1.getDlen(),
                )
                hdrn2 = Hadron(
                    File_Info_Path=self.Hadron2.getFile_Info_Path(),
                    Hadron_Type=self.Hadron2.getHadron_Type(),
                    Hadron_Position=self.Hadron2.getHadron_Position(),
                    Flavor=self.Hadron2.getFlavor(),
                    Momentum=H2_Momentum,
                    LGIrrep=H2_Group,
                    Displacement=self.Hadron2.getDisplacement(),
                    dlen=self.Hadron2.getDlen(),
                )
                ForFactor = self.Numerical_Coefficients[i]
                T[f"combi_{i}"] = {"Hadrons": [hdrn1, hdrn2], "Factor": ForFactor}
            self.alIn = T
        elif twohadron_type == "MesonMeson":
            if self.strangeness is None:
                raise ValueError("For MesonMeson operators you must specifiy the strangeness!")
            Hierarchy_0 = (
                self.Hadron1.getHadron_Type().split("_")[0]
                + "_"
                + self.Hadron2.getHadron_Type().split("_")[0]
                + "_operators"
            )
            Hierarchy_1 = momentum(self.Total_Momentum)["mom_path"]
            Hierarchy_2 = self.LGIrrep
            Hierarchy_3 = "S=" + str(self.strangeness) + "_"
            Hierarchy_3 += (
                momentumMH(self.Hadron1.getMomentum()) + "_" + self.Hadron1.getGroup() + "_"
            )
            Hierarchy_3 += (
                momentumMH(self.Hadron2.getMomentum())
                + "_"
                + self.Hadron2.getGroup()
                + "_"
                + self.OpNum
            )
            self.two_H_path = (
                "/" + Hierarchy_0 + "/" + Hierarchy_1 + "/" + Hierarchy_2 + "/" + Hierarchy_3
            )
            log.info(f"Path of the two hadron operator: {self.two_H_path}")
            self.N, self.Numerical_Coefficients, self.Hadron_TotalCombi = _read_operator_table(
                self.File_Info_Path, self.two_H_path, self.Position
            )
            T = {}
            for i in range(self.N):
                hdrn1, hdrn2, extra_factor = _meson_pair(
                    self.Hadron1, self.Hadron2, self.Hadron_TotalCombi[i]
                )
                ForFactor = self.Numerical_Coefficients[i] * extra_factor
                T[f"combi_{i}"] = {"Hadrons": [hdrn1, hdrn2], "Factor": ForFactor}
            self.alIn = T
        else:
            raise ValueError(f" Unrecognized type of two-hadron operator {twohadron_type}")

    def getN(self):
        return self.N

    def getallCombi(self):
        return self.alIn

    def __mul__(self, other):
        if isinstance(other, Hadron):
            T_Mul = {}
            for i in range(self.N):
                hdrn123 = self.alIn[f"combi_{i}"]["Hadrons"] + [other]
                ForFactor = self.alIn[f"combi_{i}"]["Factor"]
                T_Mul[f"combi_{i}"] = {"Hadrons": hdrn123, "Factor": ForFactor}
            return T_Mul
        elif isinstance(other, TwoHadron):
            T_Mul = {}
            counter = 0
            for comb_x in self.getallCombi():
                for comb_y in other.getallCombi():
                    hdrns = (
                        self.getallCombi()[comb_x]["Hadrons"]
                        + other.getallCombi()[comb_y]["Hadrons"]
                    )
                    FFactor = (
                        self.getallCombi()[comb_x]["Factor"] * other.getallCombi()[comb_y]["Factor"]
                    )
                    T_Mul[f"combi_{counter}"] = {"Hadrons": hdrns, "Factor": FFactor}
                    counter += 1
            return T_Mul
        elif isinstance(other, dict):
            if not all(i.startswith("combi_") for i in other):
                raise TypeError("Undefined multiplicaton with a TwoHadron object")
            T_Mul = {}
            counter = 0
            for comb_x in self.getallCombi():
                for comb_y in other:
                    hdrns = self.getallCombi()[comb_x]["Hadrons"] + other[comb_y]["Hadrons"]
                    FFactor = self.getallCombi()[comb_x]["Factor"] * other[comb_y]["Factor"]
                    T_Mul[f"combi_{counter}"] = {"Hadrons": hdrns, "Factor": FFactor}
                    counter += 1
            return T_Mul

    def __rmul__(self, other):
        if isinstance(other, Hadron):
            return self * other
        elif isinstance(other, dict):
            return self * other
        else:
            raise TypeError("Undefined multiplication with a two-hadron operator")


class ThreeHadron:
    def __init__(
        self,
        File_Info_Path=None,
        Total_Momentum=None,
        LGIrrep=None,
        Hadron1=None,
        Hadron2=None,
        Hadron3=None,
        OpNum=None,
        strangeness=None,
    ):
        self.File_Info_Path = File_Info_Path
        self.Total_Momentum = Total_Momentum
        self.LGIrrep = LGIrrep
        self.Hadron1 = Hadron1
        self.Hadron2 = Hadron2
        self.Hadron3 = Hadron3
        self.strangeness = strangeness
        pos1 = self.Hadron1.getHadron_Position()[0]
        pos2 = self.Hadron2.getHadron_Position()[0]
        pos3 = self.Hadron3.getHadron_Position()[0]
        if (pos1 != pos2) or pos2 != pos3:
            raise ValueError("All of the hadrons must be on the same time slice!")
        if self.Hadron1.getHadron_Position()[0] not in [0, 1]:
            raise ValueError("Hadron operator must be either on sink or source")
        self.Position = self.Hadron1.getHadron_Position()[0]
        self.OpNum = OpNum
        if OpNum is None:
            self.OpNum = "0"
        else:
            if isinstance(OpNum, (int, float)):
                self.OpNum = str(OpNum)
            else:
                self.OpNum = OpNum
        if (
            (self.Hadron1.getHadron_Type() == "meson_operators")
            and (self.Hadron2.getHadron_Type() == "meson_operators")
            and (self.Hadron3.getHadron_Type() == "baryon_operators")
        ):
            self.threehadron_type = "meson_meson_baryon_operators"
        elif (
            (self.Hadron1.getHadron_Type() == "meson_operators")
            and (self.Hadron2.getHadron_Type() == "meson_operators")
            and (self.Hadron3.getHadron_Type() == "meson_operators")
        ):
            self.threehadron_type = "meson_meson_meson_operators"
        else:
            raise ValueError(
                "Unrecognized type of two-hadron operators. You can have MesonBaryon, BaryonBaryon or MesonMeson"
            )
        # the two operator files differ only in the column holding the irrep row of hadron 3
        if self.threehadron_type == "meson_meson_baryon_operators":
            H3_Group_column = 13
        elif self.threehadron_type == "meson_meson_meson_operators":
            H3_Group_column = 14
        else:
            raise ValueError(f" Unrecognized type of three-hadron operator {self.threehadron_type}")
        if self.strangeness is None:
            raise ValueError(
                "For meson_meson_baryon_operators operators you must specifiy the strangeness!"
            )
        Hierarchy_0 = (
            self.Hadron1.getHadron_Type().split("_")[0]
            + "_"
            + self.Hadron2.getHadron_Type().split("_")[0]
        )
        Hierarchy_0 += "_" + self.Hadron3.getHadron_Type().split("_")[0] + "_operators"
        Hierarchy_1 = momentum(self.Total_Momentum)["mom_path"]
        Hierarchy_2 = self.LGIrrep
        Hierarchy_3 = "S=" + str(self.strangeness) + "_"
        Hierarchy_3 += momentumMH(self.Hadron1.getMomentum()) + "_" + self.Hadron1.getGroup() + "_"
        Hierarchy_3 += momentumMH(self.Hadron2.getMomentum()) + "_" + self.Hadron2.getGroup() + "_"
        Hierarchy_3 += (
            momentumMH(self.Hadron3.getMomentum())
            + "_"
            + self.Hadron3.getGroup()
            + "_"
            + self.OpNum
        )
        self.three_H_path = (
            "/" + Hierarchy_0 + "/" + Hierarchy_1 + "/" + Hierarchy_2 + "/" + Hierarchy_3
        )
        log.info(f"Path of the three hadron operator: {self.three_H_path}")
        self.N, self.Numerical_Coefficients, self.Hadron_TotalCombi = _read_operator_table(
            self.File_Info_Path, self.three_H_path, self.Position
        )
        T = {}
        for i in range(self.N):
            hdrn1, hdrn2, extra_factor = _meson_pair(
                self.Hadron1, self.Hadron2, self.Hadron_TotalCombi[i]
            )
            ForFactor = self.Numerical_Coefficients[i] * extra_factor
            H3_Flavor = self.Hadron3.getFlavor()
            H3_Momentum = tuple(self.Hadron_TotalCombi[i][10:13].tolist())
            H3_Dis = self.Hadron3.getDisplacement()
            H3_Group = (
                self.Hadron3.getGroup() + "_" + str(self.Hadron_TotalCombi[i][H3_Group_column])
            )
            H3_dlen = self.Hadron3.getDlen()
            hdrn3 = Hadron(
                File_Info_Path=self.Hadron3.getFile_Info_Path(),
                Hadron_Type=self.Hadron3.getHadron_Type(),
                Hadron_Position=self.Hadron3.getHadron_Position(),
                Flavor=H3_Flavor,
                Momentum=H3_Momentum,
                LGIrrep=H3_Group,
                Displacement=H3_Dis,
                dlen=H3_dlen,
            )
            T[f"combi_{i}"] = {"Hadrons": [hdrn1, hdrn2, hdrn3], "Factor": ForFactor}
        self.alIn = T

    def getN(self):
        return self.N

    def getallCombi(self):
        return self.alIn

    def __mul__(self, other):
        if isinstance(other, Hadron):
            T_Mul = {}
            for i in range(self.N):
                hdrn123 = self.alIn[f"combi_{i}"]["Hadrons"] + [other]
                ForFactor = self.alIn[f"combi_{i}"]["Factor"]
                T_Mul[f"combi_{i}"] = {"Hadrons": hdrn123, "Factor": ForFactor}
            return T_Mul
        elif isinstance(other, (TwoHadron, ThreeHadron)):
            T_Mul = {}
            counter = 0
            for comb_x in self.getallCombi():
                for comb_y in other.getallCombi():
                    hdrns = (
                        self.getallCombi()[comb_x]["Hadrons"]
                        + other.getallCombi()[comb_y]["Hadrons"]
                    )
                    FFactor = (
                        self.getallCombi()[comb_x]["Factor"] * other.getallCombi()[comb_y]["Factor"]
                    )
                    T_Mul[f"combi_{counter}"] = {"Hadrons": hdrns, "Factor": FFactor}
                    counter += 1
            return T_Mul
        elif isinstance(other, dict):
            if not all(i.startswith("combi_") for i in other):
                raise TypeError("Undefined multiplicaton with a TwoHadron object")
            T_Mul = {}
            counter = 0
            for comb_x in self.getallCombi():
                for comb_y in other:
                    hdrns = self.getallCombi()[comb_x]["Hadrons"] + other[comb_y]["Hadrons"]
                    FFactor = self.getallCombi()[comb_x]["Factor"] * other[comb_y]["Factor"]
                    T_Mul[f"combi_{counter}"] = {"Hadrons": hdrns, "Factor": FFactor}
                    counter += 1
            return T_Mul

    def __rmul__(self, other):
        if isinstance(other, (Hadron, TwoHadron, dict)):
            return self * other
        else:
            raise TypeError("Undefined multiplication with a three-hadron operator")
