"""Choice of the contraction engine.

``"factorized"`` (default)
    every hadron enters a cluster once, as a tensor over its own elemental terms, and
    every perambulator once; see ``contraction/factorized.py``.
``"stacked"``
    the engine of version 2.0: every combination of the elemental terms of all hadrons
    of a cluster is enumerated and the perambulators are stacked accordingly; see
    ``contraction/single.py`` and ``contraction/plan.py``.

Both give the same correlators up to floating-point rounding.  The default can be set
with ``set_default_engine`` or, before the package is imported, with the environment
variable ``PYTORTRACTOR_ENGINE``; ``PyCorrTorch(..., engine=...)`` overrides it for one
correlator.
"""

import os
import warnings

ENGINES = ("factorized", "stacked")


def _checked(name):
    normalized = str(name).strip().lower()
    if normalized not in ENGINES:
        raise ValueError(f"Unknown contraction engine {name!r}; choose one of {ENGINES}")
    return normalized


def _from_environment():
    value = os.environ.get("PYTORTRACTOR_ENGINE", "").strip()
    if not value:
        return "factorized"
    try:
        return _checked(value)
    except ValueError:
        warnings.warn(f"PYTORTRACTOR_ENGINE={value!r} is not one of {ENGINES}; using 'factorized'", stacklevel=2)
        return "factorized"


_default_engine = _from_environment()


def set_default_engine(name):
    """Engine used by ``PyCorrTorch`` when no ``engine`` is given: ``"factorized"`` or ``"stacked"``."""
    global _default_engine
    _default_engine = _checked(name)


def get_default_engine():
    return _default_engine


def resolve_engine(name=None):
    """``name`` if given, the default engine otherwise."""
    return _default_engine if name is None else _checked(name)
