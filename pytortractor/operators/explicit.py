"""Perambulators with explicit spin indices.

These classes combine the topology of a cluster (``Perambulator_Container``) with the
elemental terms of the hadron operators taking part in it (``hadron_info_multiplier``).
"""

from ..clustering.topology import Perambulator, Perambulator_Container
from ..indices import index_map


class ExplicitPerambulator:
    # onecomb_info is one element of hadron_info_multiplier
    def __init__(self, perambulator: Perambulator, onecomb_info):
        self.perambulator = perambulator
        self.onecomb_info = onecomb_info

    def getPerambulator(self):
        return self.perambulator

    def getH(self):
        return tuple(self.getPerambulator().getH().tolist())

    def getH_Bar(self):
        return tuple(self.getPerambulator().getH_Bar().tolist())

    def getQ(self):
        return tuple(self.getPerambulator().getQ().tolist())

    def getQ_Bar(self):
        return tuple(self.getPerambulator().getQ_Bar().tolist())

    def getS(self):
        return self.onecomb_info[tuple(self.getPerambulator().getQ().tolist())].item()

    def getS_Bar(self):
        return self.onecomb_info[tuple(self.getPerambulator().getQ_Bar().tolist())].item()

    def getDis(self):
        return self.onecomb_info[tuple(self.getPerambulator().getH().tolist())]["dis"]

    def getDis_Bar(self):
        return self.onecomb_info[tuple(self.getPerambulator().getH_Bar().tolist())]["dis"]

    def getFF_H(self):
        if self.getH()[0] == 0:
            ff1 = (
                self.onecomb_info[tuple(self.getPerambulator().getH().tolist())]["Factor"]
                .item()
                .conjugate()
            )
        elif self.getH()[0] in [1, 2, 3]:
            ff1 = self.onecomb_info[tuple(self.getPerambulator().getH().tolist())]["Factor"].item()
        else:
            raise ValueError("A hadron can be either on sink 1 or source 0")
        return ff1

    def getFF_H_Bar(self):
        if self.getH_Bar()[0] == 0:
            ff2 = (
                self.onecomb_info[tuple(self.getPerambulator().getH_Bar().tolist())]["Factor"]
                .item()
                .conjugate()
            )
        elif self.getH_Bar()[0] in [1, 2, 3]:
            ff2 = self.onecomb_info[tuple(self.getPerambulator().getH_Bar().tolist())][
                "Factor"
            ].item()
        else:
            raise ValueError("A hadron can be either on sink 1 or source 0")
        return ff2

    def getFlavor(self):
        return self.getPerambulator().getFlvr()


class ExplicitPerambulator_Container_OneComb:
    def __init__(self, perambulator_container: Perambulator_Container, onecomb_info):
        self.perambulator_container = perambulator_container
        self.onecomb_info = onecomb_info

    def getModeInfos(self):
        non_ex_perambulators = self.perambulator_container.getPerambulators()
        hadrons_NB = [tuple(hadron.getH().tolist()) for hadron in non_ex_perambulators]
        hadrons_B = [tuple(hadron.getH_Bar().tolist()) for hadron in non_ex_perambulators]
        hadrons_all = hadrons_NB + hadrons_B
        hadrons_all = set(hadrons_all)
        mom_dis_paths, index_list = [], []
        for hadron in hadrons_all:
            if hadron[0] in [2, 3]:
                continue
            q0, q1 = hadron + (0,), hadron + (1,)
            contraction_indices = index_map[q0] + index_map[q1]
            MomDis_Info = self.onecomb_info[hadron]["MomDis"]
            if list(MomDis_Info.keys())[0] == "MD":
                link = str(hadron[0]) + "D_" + MomDis_Info["MD"]
            elif list(MomDis_Info.keys())[0] == "MT":
                q2 = hadron + (2,)
                link = str(hadron[0]) + "T_" + MomDis_Info["MT"]
                contraction_indices = contraction_indices + index_map[q2]
            else:
                raise ValueError("Failed to identiy the Modes")
            mom_dis_paths.append(link)
            index_list.append(contraction_indices)
        return {"mom_dis_info": mom_dis_paths, "index_info": tuple(index_list)}
        # At the end we have the following informations:
        # mom_dis_info       = [path_MDT0, path_MDT1, ....]
        # index_info         = [MDT0_FullIndices, MDT1_FullIndices, ...]

    def getExplicit_Perambulators(self):
        non_ex_perambulators = self.perambulator_container.getPerambulators()
        return [ExplicitPerambulator(P, self.onecomb_info) for P in non_ex_perambulators]


class Final_Perambulator_Container:
    # all_comb is the result of hadron_info_multiplier
    def __init__(self, perambulator_container: Perambulator_Container, all_comb):
        self.perambulator_container = perambulator_container
        self.all_comb = all_comb

    def getExplicit_Perambulator_Containers(self):
        one_perambulator_container_to_all_explicit = []
        for onecomb_info in self.all_comb:
            one_perambulator_container_to_all_explicit.append(
                ExplicitPerambulator_Container_OneComb(
                    self.perambulator_container, onecomb_info
                ).getExplicit_Perambulators()
            )
        return one_perambulator_container_to_all_explicit

    def getModeInfos(self):
        tracking_momdis = (
            set()
        )  # This is to see we have different mode informations in one container or not!
        all_momdis_info = (
            []
        )  # In case the displacement itself changes in the different combinations!
        indices_info = (
            set()
        )  # We expect, for one Final_Container, i.e., a container with all possiblities, that
        # the indizes of the laphs do not change, since the final container is simply one conainer with
        # all possiblie spin combinations! However, the modes themselves could change in regard of momentum/dis
        for onecomb_info in self.all_comb:
            exp_result_mode_info = ExplicitPerambulator_Container_OneComb(
                self.perambulator_container, onecomb_info
            ).getModeInfos()
            tracking_momdis.add(tuple(exp_result_mode_info["mom_dis_info"]))
            all_momdis_info.append(exp_result_mode_info["mom_dis_info"])
            indices_info.add(tuple(exp_result_mode_info["index_info"]))
        if len(indices_info) != 1:
            raise ValueError("Failed to extrac the indices of the Modes")
        indices_information = list(indices_info)[0]
        return {"Mode_Index_Info": indices_information, "MDT_Info": all_momdis_info}
