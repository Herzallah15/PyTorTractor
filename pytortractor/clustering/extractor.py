"""Read a Wick-diagram file and rewrite it in terms of unique clusters."""

import h5py
import numpy as np

from ..logs import get_logger
from .topology import Diagram, Diagram_Container, Perambulator

log = get_logger(__name__)


def Perambulator_Flavor(flavor):
    if np.all(flavor == np.array([7, 7, 7])):
        return "Light"
    elif np.all(flavor == np.array([8, 8, 8])):
        return "Strange"
    elif np.all(flavor == np.array([9, 9, 9])):
        return "Charm"
    else:
        raise ValueError("Error in extracting quark flavor for wictrackt_to_np_extractor")


# rewrite the results of a process into unique clusters
# The final result of this is at least as good as the result of Wicktrackt.. but here it is more precise and analyzed!
def cluster_extractor(Path_Diagrams=None, Sub_Path=None):
    # p is of the form     array([[1, 0, 0], [1, 1, 2], [7,7,7]]), i.e. [Q_NB, Q_B, flavor]
    # d is of the form array([[[1, 0, 0],[1, 1, 2]],
    # [[0, 1, 2], [0, 0, 0]], ...])
    def perambulator_extractor(p):
        Q, Q_Bar = p[0], p[1]
        H, H_Bar = Q[:2], Q_Bar[:2]
        Flavor = Perambulator_Flavor(p[2])
        return Perambulator(Q, Q_Bar, H, H_Bar, Flavor)

    def diagram_extractor(dgrmn, d):
        perambulators = []
        for p in d:
            perambulators.append(perambulator_extractor(p))
        return Diagram(dgrmn, *perambulators).organize()

    organized_diagrams = []
    numerical_factors_of_diagrams = []
    with h5py.File(Path_Diagrams, "r") as all_results0:
        if Sub_Path is not None:
            all_results = all_results0[Sub_Path]
        else:
            all_results = all_results0
        N = all_results["Results"].attrs["number_of_diagrams"]
        for i in range(N):
            numerical_factors_of_diagrams.append(
                all_results["Results"]["Diagram_" + str(i)]["Factor"][()]
            )
            organized_diagrams.append(
                diagram_extractor(i, all_results["Results"]["Diagram_" + str(i)]["Topology"][:])
            )
    all_results_unclustered = Diagram_Container(organized_diagrams)
    all_results_clusterd = all_results_unclustered.do_clustering()
    log.info(f"Diagrams have been successfully clustered! There are {len(all_results_clusterd)} clusters")
    return all_results_clusterd, numerical_factors_of_diagrams
