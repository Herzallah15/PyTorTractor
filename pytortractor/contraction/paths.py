"""Contraction paths for opt_einsum, found once and reused.

Finding a good pairwise contraction order is expensive compared to a small tensor
contraction, and the same einsum expressions come back for every pair of time slices.
The paths are therefore kept in two process-wide caches:

``DEFAULT_PATHS``
    paths chosen by opt_einsum's default optimiser. The key is the exact expression
    plus the operand shapes, so the cached path is the path opt_einsum would pick
    again and the order of the floating-point operations does not change.

``SEARCHED_PATHS``
    paths found by the randomised search that is used for large contractions.
    Expressions that differ only in the naming of their indices share one entry
    (see ``NormalizePattern``).
"""

import opt_einsum as oe

DEFAULT_PATHS = {}
SEARCHED_PATHS = {}


def NormalizePattern(Mode_Indices, Ps_In, Ps_Out):
    """Rename the indices of an einsum expression in order of first appearance."""
    ain = {}
    counter = 0
    M_idx = ""
    Ps_In_idx = ""
    Ps_Out_idx = ""
    for i in Mode_Indices:
        if i not in ain:
            ain[i] = chr(65 + counter)
            counter += 1
        M_idx += ain[i]
    for i in Ps_In:
        if i not in ain:
            ain[i] = chr(65 + counter)
            counter += 1
        Ps_In_idx += ain[i]
    for i in Ps_Out:
        if i not in ain:
            ain[i] = chr(65 + counter)
            counter += 1
        Ps_Out_idx += ain[i]
    return f"{M_idx},{Ps_In_idx}->{Ps_Out_idx}"


def default_path(expression, operands):
    """Path of opt_einsum's default optimiser for ``expression``, cached."""
    key = (expression, tuple([tuple(tensor.shape) for tensor in operands]))
    path = DEFAULT_PATHS.get(key)
    if path is None:
        path = oe.contract_path(expression, *operands)[0]
        DEFAULT_PATHS[key] = path
    return path


def clear_path_cache():
    """Forget all cached contraction paths."""
    DEFAULT_PATHS.clear()
    SEARCHED_PATHS.clear()
