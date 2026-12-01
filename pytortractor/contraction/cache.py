"""Caches for everything that does not depend on the time slices.

A correlator is usually evaluated for many (sink time, source time) pairs. The
expensive bookkeeping, i.e. reading and clustering the Wick diagrams and expanding the
hadron operators into their elemental spin structures, only depends on the Wick-diagram
file and on the hadron operators. It is computed once and looked up afterwards.

``CLUSTERS``        clustered Wick diagrams (both engines)
``SETUPS``          prepared correlators of the stacked engine
``PLANS``           cluster layouts of the factorized engine, per Wick-diagram file
``OPERATOR_TERMS``  elemental terms of single-hadron operators (factorized engine)

Cached objects are identified by what determines them, not by object identity:

* files by ``(absolute path, modification time, size)``, so a file that is rewritten
  is read again; a file replaced by a different one with the same size and
  modification time is not noticed (``clear_caches()`` drops everything);
* hadron operators by all quantities that enter their elemental expansion.

Anything that cannot be identified this way is simply computed without caching.
"""

import os
from collections import OrderedDict

import numpy as np

from ..clustering.extractor import cluster_extractor
from ..operators import multi_hadron
from .paths import DEFAULT_PATHS, FACTORIZED_PATHS, SEARCHED_PATHS, clear_path_cache


class LRUCache:
    """A small least-recently-used cache; ``get`` returns ``None`` for unknown keys."""

    def __init__(self, maxsize):
        self.maxsize = maxsize
        self.hits = 0
        self.misses = 0
        self._data = OrderedDict()

    def __len__(self):
        return len(self._data)

    def get(self, key):
        try:
            value = self._data[key]
        except KeyError:
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key, value):
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)

    def clear(self):
        self._data.clear()
        self.hits = 0
        self.misses = 0


# clustered Wick diagrams, one entry per (file, sub-path)
CLUSTERS = LRUCache(maxsize=64)
# prepared correlators, one entry per (file, sub-path, hadron operators).  A two-hadron
# operator contributes one entry per term, so a correlator matrix needs a few hundred.
SETUPS = LRUCache(maxsize=2048)
# factorized engine: cluster layouts per (file, sub-path), elemental terms per operator
PLANS = LRUCache(maxsize=64)
OPERATOR_TERMS = LRUCache(maxsize=4096)

_enabled = True


def set_cache_enabled(enabled):
    """Switch the reuse of clustered diagrams, prepared correlators, cluster layouts and
    operator terms on or off (contraction paths are always reused)."""
    global _enabled
    _enabled = bool(enabled)
    if not _enabled:
        CLUSTERS.clear()
        SETUPS.clear()
        PLANS.clear()
        OPERATOR_TERMS.clear()


def cache_enabled():
    return _enabled


def set_cache_size(setups=None, clusters=None, plans=None, operator_terms=None):
    """Change how many prepared correlators, clustered diagram files, cluster layouts and
    operator expansions are kept."""
    if setups is not None:
        SETUPS.maxsize = int(setups)
    if clusters is not None:
        CLUSTERS.maxsize = int(clusters)
    if plans is not None:
        PLANS.maxsize = int(plans)
    if operator_terms is not None:
        OPERATOR_TERMS.maxsize = int(operator_terms)


def clear_caches():
    """Drop all cached diagrams, prepared correlators, operator tables and contraction paths."""
    CLUSTERS.clear()
    SETUPS.clear()
    PLANS.clear()
    OPERATOR_TERMS.clear()
    multi_hadron._TABLES.clear()
    clear_path_cache()


def cache_info():
    """Number of entries (and hits / misses) of every cache."""
    return {
        "clusters": {"entries": len(CLUSTERS), "hits": CLUSTERS.hits, "misses": CLUSTERS.misses},
        "setups": {"entries": len(SETUPS), "hits": SETUPS.hits, "misses": SETUPS.misses},
        "operator_tables": {"entries": len(multi_hadron._TABLES)},
        "default_paths": {"entries": len(DEFAULT_PATHS)},
        "searched_paths": {"entries": len(SEARCHED_PATHS)},
        "plans": {"entries": len(PLANS), "hits": PLANS.hits, "misses": PLANS.misses},
        "operator_terms": {"entries": len(OPERATOR_TERMS), "hits": OPERATOR_TERMS.hits,
                           "misses": OPERATOR_TERMS.misses},
        "factorized_paths": {"entries": len(FACTORIZED_PATHS)},
    }


def file_signature(path):
    """``(absolute path, modification time, size)`` of a file; ``None`` if that fails."""
    try:
        status = os.stat(path)
        return (os.path.abspath(path), status.st_mtime_ns, status.st_size)
    except (OSError, TypeError, ValueError):
        return None


def hadron_signature(hadron):
    """Everything that determines the elemental expansion of a single-hadron operator.

    Returns ``None`` if the operator cannot be identified reliably.
    """
    if hadron.File_Info_Path is None:
        file_part = None
    else:
        file_part = file_signature(hadron.File_Info_Path)
        if file_part is None:
            return None
    if hadron.added_hadron_info is None:
        added_part = None
    else:
        coefficients, spin_structures, n_terms, n_columns = hadron.added_hadron_info
        coefficients = np.asarray(coefficients)
        spin_structures = np.asarray(spin_structures)
        added_part = (
            coefficients.dtype.str,
            coefficients.shape,
            coefficients.tobytes(),
            spin_structures.dtype.str,
            spin_structures.shape,
            spin_structures.tobytes(),
            int(n_terms),
            int(n_columns),
        )
    return (
        file_part,
        hadron.Hadron_Type,
        tuple(hadron.Hadron_Position),
        hadron.Flavor,
        tuple(hadron.Momentum),
        hadron.LGIrrep,
        hadron.Displacement,
        hadron.dlen,
        hadron.jF,
        added_part,
    )


def setup_key(Hadrons, Path_Wicktract, Wick_subpath):
    """Cache key of a prepared correlator, or ``None`` if it must not be cached."""
    if not _enabled:
        return None
    wick_part = file_signature(Path_Wicktract)
    if wick_part is None:
        return None
    try:
        hadron_parts = []
        for hadron in Hadrons:
            hadron_part = hadron_signature(hadron)
            if hadron_part is None:
                return None
            hadron_parts.append(hadron_part)
        key = (wick_part, Wick_subpath, tuple(hadron_parts))
        hash(key)
    except Exception:
        return None
    return key


def clustered_diagrams(Path_Diagrams, Sub_Path):
    """``cluster_extractor`` with reuse of the result for an unchanged file.

    The returned objects are shared between all callers and must not be modified.
    """
    key = None
    if _enabled:
        wick_part = file_signature(Path_Diagrams)
        if wick_part is not None:
            try:
                key = (wick_part, Sub_Path)
                hash(key)
            except TypeError:
                key = None
    if key is None:
        return cluster_extractor(Path_Diagrams=Path_Diagrams, Sub_Path=Sub_Path)
    clustered = CLUSTERS.get(key)
    if clustered is None:
        clustered = cluster_extractor(Path_Diagrams=Path_Diagrams, Sub_Path=Sub_Path)
        CLUSTERS.put(key, clustered)
    return clustered
