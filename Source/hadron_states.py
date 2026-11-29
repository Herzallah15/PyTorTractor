"""Entry point with the version_1 module name ``hadron_states``.

``from hadron_states import *`` (or ``%run Source/hadron_states.py``) provides the names of
``pytortractor.legacy``. The implementation is in pytortractor.wick.states.
"""
import os as _os
import sys as _sys

_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _root not in _sys.path:
    _sys.path.insert(0, _root)

from pytortractor.legacy import *  # noqa: E402,F401,F403
