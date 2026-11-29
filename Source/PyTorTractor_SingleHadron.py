"""Entry point with the version_1 module name ``PyTorTractor_SingleHadron``.

``from PyTorTractor_SingleHadron import *`` (or ``%run Source/PyTorTractor_SingleHadron.py``) provides the names of
``pytortractor.legacy``. The implementation is in pytortractor.contraction.single.
"""
import os as _os
import sys as _sys

_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _root not in _sys.path:
    _sys.path.insert(0, _root)

from pytortractor.legacy import *  # noqa: E402,F401,F403
