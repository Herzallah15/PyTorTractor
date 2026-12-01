"""The correlator checks of ``version_1/UnitTests/Unit_Tests.py`` against the current package.

Every entry of ``regression_references.CORRELATORS`` is evaluated exactly as version_1
did: the hadrons come from the correlator string (``Hadrons_from_Strings``), the Wick
diagrams from ``Basic_Tests.hdf5``, the data from configuration 1, and the values for
``t = 0, 1, ...`` are compared with the stored reference values.
"""

import pytest

from regression_references import CORRELATORS
from regression_support import assert_matches, data_path, operator_files, quiet, require


@pytest.mark.parametrize("entry", CORRELATORS, ids=[entry["name"] for entry in CORRELATORS])
def test_correlator(entry, request):
    require("Basic_Tests.hdf5", *operator_files(entry["string"]))
    config1 = request.getfixturevalue("config1")
    triplets = None
    if entry["triplets"] == "compressed":
        triplets = request.getfixturevalue("triplets_compressed")
    elif entry["triplets"] == "full":
        triplets = request.getfixturevalue("triplets_full")

    from pytortractor import Hadrons_from_Strings, PyCorrTorch

    info = quiet(Hadrons_from_Strings, string=entry["string"], **entry["options"])
    hadrons = quiet(info.get_Hadrons)
    sub_path = quiet(info.get_Wickpath)
    values = []
    for t in range(entry["times"]):
        if entry["kind"] == "current":
            correlator = quiet(PyCorrTorch, SinkTime=None, current_time=t, SourceTime=0, Hadrons=hadrons,
                               Path_Wicktract=data_path("Basic_Tests.hdf5"), Wick_subpath=sub_path)
            value = quiet(correlator.TorchTractor, All_Perambulators=config1["perambulators"],
                          ModeDoublets=config1["doublets"], ModeTriplets=None,
                          all_SG_perambulators=config1["sparse"])
        else:
            correlator = quiet(PyCorrTorch, SinkTime=t, SourceTime=0, Hadrons=hadrons,
                               Path_Wicktract=data_path("Basic_Tests.hdf5"), Wick_subpath=sub_path)
            value = quiet(correlator.TorchTractor, All_Perambulators=config1["perambulators"],
                          ModeDoublets=config1["doublets"], ModeTriplets=triplets)
        values.append(value)
    reference = [entry["factor"] * value for value in entry["reference"][: entry["times"]]]
    assert_matches(entry["name"], values, reference, entry["tolerance"])
