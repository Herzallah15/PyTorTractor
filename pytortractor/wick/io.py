"""Reading and writing of Wick-contraction results (HDF5)."""

import os
import warnings
from datetime import datetime

import h5py
import numpy as np

from ..logs import get_logger
from .contraction import OpTimeSlice
from .hadrons import h2, h3, h4, hdrn, mh2, mh3, mh4, mhdrn

log = get_logger(__name__)


def flavor_specifier(flavor):
    if flavor in ["u", "d", "uB", "dB", "Y", "YB"]:
        return [7, 7, 7]  # Light
    elif flavor in ["s", "sB"]:
        return [8, 8, 8]  # Strange
    elif flavor in ["c", "cB"]:
        return [9, 9, 9]  # Charm
    else:
        raise ValueError("Error in extracting quark flavor for wictrackt_to_np_extractor")


def wictrackt_to_np_extractor(dgrms_list):
    list_of_diagrams = []
    hadron_seen = []
    quark_seen = set()
    for diagram in dgrms_list:
        list_of_propagators = []
        for propagator in diagram.gpropagators():
            hadron1, hadron2 = propagator.ghdrn1(), propagator.ghdrn2()
            if hadron1 not in hadron_seen:
                hadron_seen.append(hadron1)
            if hadron2 not in hadron_seen:
                hadron_seen.append(hadron2)
            q1 = propagator.gbar()
            q2 = propagator.gnbar()
            flavor = flavor_specifier(propagator.gnbar().gflvr())
            Q_NB = [q2.gtm(), q2.ghdrn_n(), q2.gqrk_hdrn_p()]
            Q_B = [q1.gtm(), q1.ghdrn_n(), q1.gqrk_hdrn_p()]
            list_of_propagators.append([Q_NB, Q_B, flavor])
        list_of_diagrams.append([list_of_propagators, diagram.gff()])
    return list_of_diagrams


def writeresults(dgrms_list, *operators, path=None):
    ymdhms = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path_T = f"contractions_list_{ymdhms}.hdf5"
    if (path is not None) and (not isinstance(path, str)):
        operators = (path,) + operators
        path = path_T
    if path is not None and (path.split(".")[-1] not in ["hdf5", "h5"]):
        warnings.warn(f"The file name {path!r} does not end in .hdf5 or .h5; the results are saved to "
                      f"{path_T} instead", stacklevel=2)
        path = path_T
    if any(not isinstance(operator, OpTimeSlice) for operator in operators):
        raise TypeError(
            "Error 0: For the writer method, operators must be defined on a time slice."
        )
    saving_layer = True
    counter = {0: 0, 1: 0, 2: 0, 3: 0}
    time_slice = {0: {}, 1: {}, 2: {}, 3: {}}
    for Operator in operators:
        O = Operator.hdrn_state
        t = Operator.tm
        if t not in [0, 1, 2, 3]:
            warnings.warn(
                "For the writer method, operators must be defined on a time slice. The time must be "
                "one either: 0 (src) or 1 (snk) or 2 (current1) or 3 (current3). The results of the "
                "diagram (in list form) will be saved without any information about the participating "
                "hadrons.",
                stacklevel=2,
            )
            saving_layer = False
            break
        counter[t] += 1
        if isinstance(O, hdrn):
            time_slice[t] = O.ghdrn_t() + "(" + "".join(q for q in O.gqrks()) + ")"
        elif isinstance(O, mhdrn):
            time_slice[t] = "[ "
            A_O = O.gAhdrn()
            for i, H in enumerate(A_O):
                if (i + 1) != len(A_O):
                    p_k = "+ "
                else:
                    p_k = " ]"
                time_slice[t] += H.ghdrn_t() + "(" + "".join(q for q in H.gqrks()) + ") " + p_k
        elif isinstance(O, (h2, h3, h4)):
            A_H = O.gAhdrn()
            time_slice[t] = "".join(
                H.ghdrn_t() + "(" + "".join(q for q in H.gqrks()) + ") " for H in A_H
            )
        elif isinstance(O, (mh2, mh3, mh4)):
            time_slice[t] = "[ "
            A_O = O.gAhdrn()
            for i, A_H0 in enumerate(A_O):
                A_H = A_H0.gAhdrn()
                if (i + 1) != len(A_O):
                    p_k = "+ "
                else:
                    p_k = " ]"
                time_slice[t] += (
                    "".join(H.ghdrn_t() + "(" + "".join(q for q in H.gqrks()) + ") " for H in A_H)
                    + p_k
                )
    list_of_diagrams = wictrackt_to_np_extractor(dgrms_list)
    with h5py.File(path, "w") as write_data:
        if saving_layer:
            hadron_information = write_data.create_group("Hadron_Information")
            time_slice_info = []
            for t in [0, 1, 2, 3]:
                if isinstance(time_slice[t], str) and time_slice[t]:
                    info_line = f"Time slice {t}: {time_slice[t]}"
                else:
                    info_line = f"Time slice {t}: No Hadrons"
                time_slice_info.append(info_line)
            time_slice_dataset = hadron_information.create_dataset(
                "time_slice_info",
                data=np.array(time_slice_info, dtype=h5py.special_dtype(vlen=str)),
            )
        results = write_data.create_group("Results")
        results.attrs["number_of_diagrams"] = len(list_of_diagrams)
        for i, diagram in enumerate(list_of_diagrams):
            diagram_group = results.create_group(f"Diagram_{i}")
            topology = diagram[0]
            factor = diagram[1]
            topology_array = np.array(topology)
            diagram_group.create_dataset(
                "Topology", data=topology_array
            )  # [:]->file['Results']['Diagram_0']['Topology'][:]
            diagram_group.create_dataset(
                "Factor", data=factor
            )  # ([])->file['Results']['Diagram_0']['Factor'][()]
    log.info("Results saved successfully")


def merge_hdf5_files(output_path=None, input_paths=None):
    """
    Merge multiple HDF5 files into one, keeping each file's complete structure
    under its filename as a group.
    Each input file becomes a top-level group in the output file, preserving
    all internal hierarchies, datasets, and attributes.
    """

    def copy_structure(source, dest):
        """Recursively copy all items (datasets, groups, attributes) from source to dest."""
        # Copy attributes
        for attr_name, attr_value in source.attrs.items():
            dest.attrs[attr_name] = attr_value

        # Copy all items
        for key in source.keys():
            item = source[key]
            if isinstance(item, h5py.Dataset):
                # Copy dataset with data and attributes
                dest.create_dataset(key, data=item[()], dtype=item.dtype)
                for attr_name, attr_value in item.attrs.items():
                    dest[key].attrs[attr_name] = attr_value
            elif isinstance(item, h5py.Group):
                # Create subgroup and recurse
                subgroup = dest.create_group(key)
                copy_structure(item, subgroup)

    with h5py.File(output_path, "w") as merged_file:
        for input_path in input_paths:
            # Use filename without extension as group name
            group_name = os.path.splitext(os.path.basename(input_path))[0]
            group = merged_file.create_group(group_name)

            with h5py.File(input_path, "r") as source_file:
                # Recursively copy all items from source root to new group
                copy_structure(source_file, group)

    log.info(f"Successfully merged {len(input_paths)} files into {output_path}")
