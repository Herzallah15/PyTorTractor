"""Flat namespace of the version_1 layout.

Scripts written for version_1 obtain everything through star-imports
(``from PyTorTractor import *``, ``%run ../Source/PyTorTractor.py``). This module
provides the same names, including the third-party modules (``np``, ``torch``,
``plt``, ...) that these scripts use without importing them. The modules in
``Source/`` re-export it. New code should import from the sub-packages instead.
"""

# Third-party and standard-library names used by version_1 scripts
import copy  # noqa: F401
import hashlib  # noqa: F401
import operator  # noqa: F401
import os  # noqa: F401
import pickle  # noqa: F401
import platform  # noqa: F401
import re  # noqa: F401
import warnings  # noqa: F401
from datetime import datetime  # noqa: F401
from functools import reduce  # noqa: F401
from itertools import combinations, product  # noqa: F401
from pathlib import Path  # noqa: F401
from typing import Any, List, Optional, Tuple  # noqa: F401

import h5py  # noqa: F401
import matplotlib.patches as patches  # noqa: F401
import matplotlib.pyplot as plt  # noqa: F401
import numpy as np  # noqa: F401
import opt_einsum as oe  # noqa: F401
import torch  # noqa: F401
from matplotlib.patches import Arc, FancyArrowPatch  # noqa: F401
from torch import nn  # noqa: F401

try:  # optional
    import psutil  # noqa: F401
except ImportError:  # pragma: no cover
    psutil = None

from .indices import (  # noqa: F401
    index_map,
    MDT_index_map,
    SG_Cindex_map,
    SG_Xindex_map,
    spin_index_map,
    stack_index_map,
)
from .wick.hadrons import (  # noqa: F401
    bar,
    barOH,
    h2,
    h3,
    h4,
    hdrn,
    mh2,
    mh3,
    mh4,
    mhdrn,
    qrk,
)
from .wick.states import (  # noqa: F401
    colins_reps,
    Delta,
    DMeson,
    DMesonC,
    Eta,
    fls,
    Kaon,
    KaonC,
    Lambda,
    normalize_function,
    Nucleon,
    Omega,
    Phi,
    Pion,
    Sigma,
    sigma,
    State_Detector,
    TwoHadronAnnihilation,
    twoHO,
    Xi,
)
from .wick.diagrams import (  # noqa: F401
    deep_tuple,
    dgrm,
    dgrm_container,
    einzigartige_prpgtrs,
    prpgtr,
    sgn_dgrm,
    tl_ff_prp,
)
from .wick.contraction import (  # noqa: F401
    creatograms,
    DiagramRewriter,
    hdrn_ontime,
    OpTimeSlice,
    pair_and_sign,
    qrk_ontime,
    quark_exchanger,
    wicktract,
)
from .wick.plotting import (  # noqa: F401
    diagramplot,
)
from .wick.io import (  # noqa: F401
    flavor_specifier,
    merge_hdf5_files,
    wictrackt_to_np_extractor,
    writeresults,
)
from .clustering.topology import (  # noqa: F401
    Diagram,
    Diagram_Container,
    Perambulator,
    Perambulator_Container,
)
from .clustering.extractor import (  # noqa: F401
    cluster_extractor,
    Perambulator_Flavor,
)
from .operators.naming import (  # noqa: F401
    ddir,
    mom_map,
    momentum,
    momentumMH,
    sgn,
)
from .operators.hadron import (  # noqa: F401
    er1,
    er2,
    Hadron,
    hadron_info_multiplier,
)
from .operators.multi_hadron import (  # noqa: F401
    ThreeHadron,
    TwoHadron,
)
from .operators.explicit import (  # noqa: F401
    ExplicitPerambulator,
    ExplicitPerambulator_Container_OneComb,
    Final_Perambulator_Container,
)
from .operators.strings import (  # noqa: F401
    extract_wickpath,
    Hadrons_from_Strings,
    HCounter,
    hdrn_types,
    is_meson,
    O_path_finder,
    OneHdrn_initializer,
    OneTDecomposer,
    PFiner_in1H,
    Two_path_finder,
)
from .operators.catalog import (  # noqa: F401
    single_meson_correlators,
)
from .loaders.device import (  # noqa: F401
    get_best_device,
)
from .loaders.perambulators import (  # noqa: F401
    gamma,
    GridCoordinateConverter,
    PyTor_Perambulator,
    PyTor_SG_Perambulator,
    srcsnk_exchanger,
)
from .loaders.modes import (  # noqa: F401
    check_path_MDT,
    erp_0,
    erp_1,
    erp_2,
    erp_3,
    erp_4,
    is_SS,
    PyTor_MDoublet,
    PyTor_MTriplet,
    PyTor_MTriplet_Compressed,
    PyTor_MTriplet_Full,
)
from .contraction.helpers import (  # noqa: F401
    co_to_Hadorn_co,
    combine_all,
    hdrn_type,
    pick_combis,
)
from .contraction.paths import (  # noqa: F401
    NormalizePattern,
)
from .contraction.plan import (  # noqa: F401
    Perambulator_Extractor,
    Perambulator_Mode_Handler,
    stacker,
    TorchPhase,
)
from .contraction.single import (  # noqa: F401
    PyCorrTorch_SingleCor,
)
from .contraction.correlator import (  # noqa: F401
    PyCorrTorch,
)
from .contraction.cache import (  # noqa: F401
    cache_info,
    clear_caches,
    set_cache_enabled,
    set_cache_size,
)
