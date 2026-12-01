"""PyTorTractor: hadron correlation functions from LapH/distillation data with PyTorch.

The package has two halves:

``pytortractor.wick``
    symbolic Wick contractions of hadron operators; the resulting diagrams are stored
    in HDF5 files (``writeresults``).

the other sub-packages
    numerical evaluation of these diagrams: operators with explicit spin and
    displacement structure (``operators``), loaders for perambulators and mode
    doublets/triplets (``loaders``), reduction of the diagrams to unique tensor
    contractions (``clustering``) and the contractions themselves (``contraction``).

The names below are the ones needed for typical use. ``pytortractor.legacy`` provides
the flat namespace used by scripts written for version_1.
"""

from .contraction.cache import cache_info, clear_caches, set_cache_enabled, set_cache_size
from .contraction.correlator import PyCorrTorch
from .contraction.settings import get_default_engine, set_default_engine
from .logs import set_verbose
from .contraction.helpers import combine_all
from .contraction.single import PyCorrTorch_SingleCor
from .loaders.device import get_best_device
from .loaders.modes import PyTor_MDoublet, PyTor_MTriplet
from .loaders.perambulators import PyTor_Perambulator, PyTor_SG_Perambulator
from .operators.hadron import Hadron
from .operators.multi_hadron import ThreeHadron, TwoHadron
from .operators.strings import Hadrons_from_Strings
from .wick.contraction import OpTimeSlice
from .wick.hadrons import bar
from .wick.io import merge_hdf5_files, writeresults
from .wick.states import (
    Delta,
    DMeson,
    DMesonC,
    Eta,
    Kaon,
    KaonC,
    Lambda,
    Nucleon,
    Omega,
    Phi,
    Pion,
    Sigma,
    Xi,
    sigma,
    twoHO,
)

__version__ = "2.1.0"

__all__ = [
    "Delta",
    "DMeson",
    "DMesonC",
    "Eta",
    "Hadron",
    "Hadrons_from_Strings",
    "Kaon",
    "KaonC",
    "Lambda",
    "Nucleon",
    "Omega",
    "OpTimeSlice",
    "Phi",
    "Pion",
    "PyCorrTorch",
    "PyCorrTorch_SingleCor",
    "PyTor_MDoublet",
    "PyTor_MTriplet",
    "PyTor_Perambulator",
    "PyTor_SG_Perambulator",
    "Sigma",
    "ThreeHadron",
    "TwoHadron",
    "Xi",
    "bar",
    "cache_info",
    "clear_caches",
    "combine_all",
    "get_best_device",
    "get_default_engine",
    "merge_hdf5_files",
    "set_cache_enabled",
    "set_cache_size",
    "set_default_engine",
    "set_verbose",
    "sigma",
    "twoHO",
    "writeresults",
]
