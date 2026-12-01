"""The factorized contraction engine (default engine of ``PyCorrTorch``).

A correlator is a sum over Wick diagrams, and every diagram is a product of clusters
(connected pieces).  For a product of single-hadron operators, each a list of elemental
terms (spin indices, coefficient, mode doublet or triplet), the value of a cluster is

    sum over the terms of all its hadrons of  prod(coefficients) * contraction(modes, perambulators).

The stacked engine (``single.py``, ``plan.py``) enumerates every combination of terms and
stacks one copy of every perambulator per combination; its memory and its bookkeeping grow
with the product of the numbers of terms (4096 combinations for six pions with four terms
each).  This engine keeps that sum factorized:

* Every hadron enters a cluster once.  In the ``term`` form it is a tensor over its own
  distinct spin assignments ``k``, and the perambulators attached to it are gathered on
  ``k``.  In the ``spin`` form it carries explicit spin indices: a dense spin tensor for
  mesons, the terms and a spin selector for baryons.  For every cluster the form of each
  hadron is chosen by the estimated cost of the contraction.
* Every perambulator enters once.  A cluster is a single einsum.
* The layout of the clusters depends only on the Wick-diagram file and is built once per
  file (``FactorizedPlan``).
* Within one evaluation, a cluster is evaluated once for every distinct set of operators,
  up to relabelling of hadrons on the same time slice.  This value is shared by all terms
  of multi-hadron operators that contain the same cluster.
* A sequence of sink times (or current times) is evaluated with an extra batch index, in
  chunks that fit into memory.

Tensors built from data (operator tensors, gathered perambulators, cluster values) live
only for one evaluation.  What outlives it (plans, the elemental terms of operators,
contraction paths) depends only on files and operators and is dropped by
``clear_caches()``.
"""

import contextlib
import hashlib
import itertools
import numbers
import os

import numpy as np
import opt_einsum as oe
import torch

from ..logs import get_logger
from . import cache
from .paths import FACTORIZED_PATHS
from .plan import TorchPhase

log = get_logger(__name__)

#: keyword options of ``PyCorrTorch.TorchTractor`` understood by this engine
OPTIONS = ("max_batch", "memory_limit", "share_intermediates", "compute_dtype")

#: statistics of the most recent evaluation
last_stats = {}

# Reuse of cluster values between terms and relabelled clusters (switched off in tests only).
_REUSE_CLUSTERS = True

_COMBINE_BYTES = 64 * 2**20  # working memory of the final sum over diagrams and terms


# ======================================================================================
# time slices
# ======================================================================================
def _is_sequence(value):
    if isinstance(value, torch.Tensor):
        return value.ndim > 0
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, (list, tuple, range))


def _time(value, name):
    """An integer time slice (or ``None``).  Strings of integers (``"3"``) are accepted as
    in version 2.0."""
    if value is None:
        return None
    if isinstance(value, (torch.Tensor, np.ndarray)) and value.ndim == 0:
        value = value.item()
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            raise TypeError(f"{name} must be an integer time slice, got {value!r}") from None
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    raise TypeError(f"{name} must be an integer time slice, got {value!r}")


def batch_times(sink_time, current_time):
    """``(kind, times, batched)``.

    ``kind`` is the time slice that may vary (``"sink"``, ``"current"`` or ``None``),
    ``times`` its values and ``batched`` whether a sequence was given.
    """
    sink_seq, current_seq = _is_sequence(sink_time), _is_sequence(current_time)
    if sink_seq and current_seq:
        raise ValueError("Only one of SinkTime and current_time can be a sequence of time slices")
    if sink_seq or current_seq:
        name = "SinkTime" if sink_seq else "current_time"
        times = [_time(t, name) for t in list(sink_time if sink_seq else current_time)]
        if not times:
            raise ValueError(f"{name} is an empty sequence")
        return ("sink" if sink_seq else "current"), times, True
    if sink_time is not None:
        return "sink", [_time(sink_time, "SinkTime")], False
    if current_time is not None:
        return "current", [_time(current_time, "current_time")], False
    return None, [None], False


def _group(direction, sink, source):
    """Perambulator group from an antiquark to a quark, by (slice of quark, slice of antiquark)."""
    if direction == (1, 0):
        return f"srcTime{source}_snkTime{sink}"
    if direction == (0, 1):
        return f"srcTime{sink}_snkTime{source}"
    if direction == (1, 1):
        return f"srcTime{sink}_snkTime{sink}"
    if direction == (0, 0):
        return f"srcTime{source}_snkTime{source}"
    raise ValueError(f"No perambulator between time slices {direction}")


# ======================================================================================
# plan: the operator-independent layout of all clusters of a Wick-diagram file
# ======================================================================================
class _Layout:
    """One distinct cluster: its hadrons, their quarks and the perambulators.

    ``perambulators`` holds ``(quark, antiquark, flavor)`` with quarks labelled
    ``(time slice, hadron, quark)``; time slice 1 is the sink, 0 the source, 2 a current.
    """

    __slots__ = ("hadrons", "quarks", "perambulators", "current_flavor", "has_sink", "has_current",
                 "canonical_topology", "canonical_orders")

    def __init__(self, container):
        perambulators = []
        for p in container.getPerambulators():
            quark = tuple(int(x) for x in np.asarray(p.getQ()).tolist())
            antiquark = tuple(int(x) for x in np.asarray(p.getQ_Bar()).tolist())
            perambulators.append((quark, antiquark, p.getFlvr()))
        ends = [x for p in perambulators for x in p[:2]]
        hadrons = sorted({x[:2] for x in ends})
        for h in hadrons:
            if h[0] not in (0, 1, 2):
                raise ValueError(f"Hadrons on time slice {h[0]} are not supported (1: sink, 0: source, 2: current)")
        if len(set(ends)) != len(ends):
            raise ValueError("A quark is attached to more than one perambulator")
        quarks = {h: sorted(x for x in ends if x[:2] == h) for h in hadrons}
        for h, qs in quarks.items():
            if [x[2] for x in qs] != list(range(len(qs))):
                raise ValueError(f"The quarks of hadron {h} are not numbered 0, 1, ...")
        current_flavor = {}
        for quark, antiquark, flavor in perambulators:
            if quark[0] == 2 or antiquark[0] == 2:
                if quark[:2] == antiquark[:2]:
                    raise TypeError("Current Version does not handle loop in a current")
                if quark[0] == 2 and antiquark[0] == 2:
                    raise ValueError("Failed to extract SparsGridPerambulator")
                current = quark[:2] if quark[0] == 2 else antiquark[:2]
                current_flavor.setdefault(current, flavor)
        for h in hadrons:
            if h[0] == 2 and len(quarks[h]) != 2:
                raise ValueError("Failed to access SP_Perambulator Infos")
        self.hadrons = tuple(hadrons)
        self.quarks = quarks
        self.perambulators = tuple(perambulators)
        self.current_flavor = current_flavor
        self.has_sink = any(h[0] == 1 for h in hadrons)
        self.has_current = any(h[0] == 2 for h in hadrons)

        # Relabelling the hadrons within their time slices gives the same cluster with other
        # hadron numbers.  The smallest topology reached this way identifies the class of
        # equivalent clusters; ``canonical_orders`` lists, for every relabelling that reaches
        # it, the hadrons of the layout in the order of their new numbers.
        by_slice = {}
        for h in hadrons:
            by_slice.setdefault(h[0], []).append(h)
        slices = sorted(by_slice)
        candidates = []
        for choice in itertools.product(*(itertools.permutations(range(len(by_slice[s]))) for s in slices)):
            new = {}
            for s, permutation in zip(slices, choice):
                for j, h in enumerate(by_slice[s]):
                    new[h] = (s, permutation[j])
            topology = tuple(sorted((new[q[:2]] + (q[2],), new[qb[:2]] + (qb[2],), f) for q, qb, f in perambulators))
            order = tuple(sorted(range(len(hadrons)), key=lambda j: new[hadrons[j]]))
            candidates.append((topology, order))
        self.canonical_topology = min(topology for topology, _ in candidates)
        self.canonical_orders = tuple(sorted({order for topology, order in candidates
                                              if topology == self.canonical_topology}))

    def depends(self, kind):
        """Whether the value depends on the time slice that is batched."""
        if kind == "sink":
            return self.has_sink
        if kind == "current":
            return self.has_current
        return False



class FactorizedPlan:
    """Layout of every cluster of a Wick-diagram file and the diagrams built from them.

    ``layouts``    the distinct clusters that enter a diagram with non-zero factor
    ``diagrams``   ``[(factor, (cluster numbers))]``, one entry per diagram with non-zero factor
    ``positions``  all hadron positions of the clusters
    ``classes``    ``{class number: [cluster numbers]}``: clusters that are equal up to
                   relabelling of hadrons within a time slice
    ``columns``    per cluster, the positions of its hadrons (as indices into ``positions``)
    ``orders``     per cluster, ``(relabellings, hadrons)`` arrays of indices into ``positions``:
                   its hadrons in the canonical order of its class, for every relabelling
                   that reaches the canonical topology
    """

    def __init__(self, path, sub_path=None):
        clusters, factors = cache.clustered_diagrams(path, sub_path)
        layouts, members = [], {}
        for inner in clusters.values():
            for numbers_, container in inner.items():
                for d in numbers_:
                    members.setdefault(int(d), []).append(len(layouts))
                layouts.append(_Layout(container))
        diagrams = []
        for d in sorted(members):
            factor = complex(np.asarray(factors[d]).item())
            if factor != 0:
                diagrams.append((factor, tuple(members[d])))
        used = sorted({i for _, m in diagrams for i in m})
        renumber = {i: n for n, i in enumerate(used)}
        self.layouts = tuple(layouts[i] for i in used)
        self.diagrams = tuple((f, tuple(renumber[i] for i in m)) for f, m in diagrams)
        self.n_file_diagrams = len(factors)
        self.positions = tuple(sorted({h for layout in self.layouts for h in layout.hadrons}))
        column = {h: n for n, h in enumerate(self.positions)}
        topology_class, self.classes, self.columns, self.orders = {}, {}, [], []
        for number, layout in enumerate(self.layouts):
            columns = [column[h] for h in layout.hadrons]
            self.columns.append(np.array(columns, dtype=np.int64))
            self.orders.append(np.array([[columns[j] for j in order] for order in layout.canonical_orders],
                                        dtype=np.int64))
            label = topology_class.setdefault(layout.canonical_topology, len(topology_class))
            self.classes.setdefault(label, []).append(number)
        self._specs = {}
        self._forms = {}

    def spec(self, number, signature, forms, kind):
        key = (number, signature, forms, kind)
        value = self._specs.get(key)
        if value is None:
            value = _einsum_spec(self.layouts[number], signature, forms, kind)
            self._specs[key] = value
        return value

    def forms(self, number, signature, dims, kind):
        """Form of every hadron of a cluster with the lowest estimated cost."""
        key = (number, signature, dims["N"], dims["G"], kind)
        value = self._forms.get(key)
        if value is None:
            value = _choose_forms(self, number, signature, dims, kind)
            self._forms[key] = value
        return value


def get_plan(path, sub_path=None):
    """The plan of a Wick-diagram file, reused while the file is unchanged."""
    key = None
    if cache.cache_enabled():
        signature = cache.file_signature(path)
        if signature is not None:
            key = (signature, sub_path)
            try:
                hash(key)
            except TypeError:
                key = None
    if key is not None:
        plan = cache.PLANS.get(key)
        if plan is not None:
            return plan
    plan = FactorizedPlan(path, sub_path)
    if key is not None:
        cache.PLANS.put(key, plan)
    return plan


# ======================================================================================
# operators
# ======================================================================================
def _digest(*arrays):
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def operator_identity(hadron):
    """Everything that determines the elemental terms of a single-hadron operator, apart
    from its number on the time slice.  Equal identities mean equal operators."""
    path = hadron.File_Info_Path
    added = hadron.added_hadron_info
    if added is not None:
        coefficients, spins, n_terms, width = added
        added = (_digest(coefficients, spins), int(n_terms), int(width))
    identity = (
        None if path is None else os.path.abspath(path),
        hadron.Hadron_Type,
        int(hadron.getHadron_Position()[0]),
        hadron.Flavor,
        tuple(int(x) for x in hadron.getMomentum()),
        hadron.LGIrrep,
        hadron.Displacement,
        hadron.dlen,
        complex(hadron.jF),
        added,
    )
    try:
        hash(identity)
    except TypeError:
        return ("object", id(hadron))
    return identity


def _elemental_terms(hadron, identity, file_signatures):
    """``(coefficients, spins, mode names)`` of an operator: complex coefficients, spin
    indices (0..3, one column per quark) and the mode doublet/triplet of every term.
    Read through ``Hadron.getInfo`` and reused while the operator file is unchanged."""
    key = None
    if cache.cache_enabled() and identity[0] != "object":
        file_part = None
        path = hadron.File_Info_Path
        if hadron.added_hadron_info is None and path is not None:
            if path not in file_signatures:
                file_signatures[path] = cache.file_signature(path)
            file_part = file_signatures[path]
        if file_part is not None or hadron.added_hadron_info is not None or path is None:
            key = (identity, file_part)
            terms = cache.OPERATOR_TERMS.get(key)
            if terms is not None:
                return terms
    info = hadron.getInfo()
    position = hadron.getHadron_Position()
    coefficients, spins, modes = [], [], []
    width = None
    for term in info:
        meta = term[position]
        mom_dis = meta["MomDis"]
        n_quarks = 2 if "MD" in mom_dis else 3
        if width is None:
            width = n_quarks
        elif width != n_quarks:
            raise ValueError("The terms of an operator mix mode doublets and triplets")
        coefficients.append(complex(np.asarray(meta["Factor"]).item()))
        spins.append([int(np.asarray(term[position + (q,)]).item()) - 1 for q in range(n_quarks)])
        modes.append(mom_dis["MD"] if n_quarks == 2 else mom_dis["MT"])
    if not coefficients:
        raise ValueError(f"The operator at {position} has no terms")
    spins = np.array(spins, dtype=np.int64)
    if spins.min() < 0 or spins.max() > 3:
        raise ValueError(f"Spin indices of the operator at {position} must be 1..4")
    terms = (np.array(coefficients, dtype=np.complex128), spins, tuple(modes))
    if key is not None:
        cache.OPERATOR_TERMS.put(key, terms)
    return terms


class _Operator:
    """A distinct single-hadron operator of one evaluation, its terms grouped by their spin
    assignment: ``spins[u]`` and ``groups[u] = [(coefficient, mode name), ...]``."""

    __slots__ = ("index", "time_slice", "n_quarks", "momentum", "spins", "groups", "_index_tensors")

    def __init__(self, index, hadron, terms):
        coefficients, spins, modes = terms
        groups = {}
        for c, s, m in zip(coefficients.tolist(), map(tuple, spins.tolist()), modes):
            groups.setdefault(s, []).append((complex(c), m))
        self.index = index
        self.time_slice = int(hadron.getHadron_Position()[0])
        self.n_quarks = spins.shape[1]
        self.momentum = tuple(int(x) for x in hadron.getMomentum())
        self.spins = np.array(list(groups), dtype=np.int64).reshape(len(groups), spins.shape[1])
        self.groups = list(groups.values())
        self._index_tensors = {}

    @property
    def n_groups(self):
        return len(self.groups)

    def spin_index(self, quark, device):
        """Spin index of ``quark`` for every spin assignment, as a tensor on ``device``."""
        key = (quark, str(device))
        index = self._index_tensors.get(key)
        if index is None:
            index = torch.as_tensor(self.spins[:, quark], dtype=torch.long, device=device)
            self._index_tensors[key] = index
        return index


class _Registry:
    """The distinct operators of one evaluation."""

    def __init__(self):
        self.operators = []
        self._by_identity = {}
        self._by_object = {}
        self._file_signatures = {}

    def add(self, hadron):
        """Number of the operator of ``hadron`` (equal operators get the same number)."""
        seen = self._by_object.get(id(hadron))
        if seen is not None and seen[0] is hadron:
            return seen[1]
        identity = operator_identity(hadron)
        number = self._by_identity.get(identity)
        if number is None:
            number = len(self.operators)
            terms = _elemental_terms(hadron, identity, self._file_signatures)
            self.operators.append(_Operator(number, hadron, terms))
            self._by_identity[identity] = number
        # the reference keeps the object alive, so that its id is not reused while the
        # registry exists
        self._by_object[id(hadron)] = (hadron, number)
        return number


# ======================================================================================
# einsum expressions
# ======================================================================================
def _einsum_spec(layout, signature, forms, kind):
    """Einsum expression of a cluster and its operands as ``(descriptor, shape template)``.

    ``signature[j]`` is ``(number of spin assignments, number of quarks)`` for hadron ``j``
    of the layout, or ``("J", with phase)`` for a current; ``forms[j]`` is ``"term"``,
    ``"spin"`` or ``"J"``.  Shape templates use ``"B"`` (batch), ``"N"`` (eigenvectors) and
    ``"G"`` (sparse-grid sites).
    """
    symbols = map(oe.get_symbol, itertools.count())
    with_tau = layout.depends(kind)
    tau = next(symbols) if with_tau else ""
    ev, sp, term, site, colour = {}, {}, {}, {}, {}
    for j, h in enumerate(layout.hadrons):
        quarks = layout.quarks[h]
        if forms[j] == "J":
            for q in quarks:
                sp[q] = next(symbols)
            site[h], colour[h] = next(symbols), next(symbols)
            continue
        for q in quarks:
            ev[q] = next(symbols)
        if forms[j] == "term" or len(quarks) == 3:
            term[h] = next(symbols)
        if forms[j] == "spin":
            for q in quarks:
                sp[q] = next(symbols)

    def batch(dependent):
        return (tau, ("B",)) if (with_tau and dependent) else ("", ())

    operands = []
    for j, h in enumerate(layout.hadrons):
        quarks = layout.quarks[h]
        if forms[j] == "J":
            operands.append((("current", j), sp[quarks[0]] + sp[quarks[1]], (4, 4)))
            if signature[j][1]:
                t, b = batch(kind == "current")
                operands.append((("phase", j), t + site[h], b + ("G",)))
            continue
        t, b = batch(kind == "sink" and h[0] == 1)
        evs = "".join(ev[q] for q in quarks)
        n_groups = signature[j][0]
        if forms[j] == "term" or len(quarks) == 3:
            operands.append((("terms", j), term[h] + t + evs, (n_groups,) + b + ("N",) * len(quarks)))
            if forms[j] == "spin":
                operands.append((("selector", j), term[h] + "".join(sp[q] for q in quarks),
                                 (n_groups,) + (4,) * len(quarks)))
        else:
            operands.append((("dense", j), sp[quarks[0]] + sp[quarks[1]] + t + evs, (4, 4) + b + ("N", "N")))

    number = {h: j for j, h in enumerate(layout.hadrons)}

    def end(x):
        """(index letter, dimension, hadron whose terms it is gathered on) of a quark end."""
        j = number[x[:2]]
        if forms[j] == "term":
            return term[x[:2]], signature[j][0], j
        return sp[x], 4, None

    for p, (q, qb, _) in enumerate(layout.perambulators):
        (lq, dq, gq), (lqb, dqb, gqb) = end(q), end(qb)
        if q[0] == 2 or qb[0] == 2:
            current, other = (q, qb) if q[0] == 2 else (qb, q)
            t, b = batch(kind == "current" or (kind == "sink" and other[0] == 1))
            operands.append((("sparse", p, gq, gqb), t + lq + lqb + site[current[:2]] + colour[current[:2]] + ev[other],
                             b + (dq, dqb, "G", 3, "N")))
            continue
        t, b = batch(kind == "sink" and (q[0] == 1 or qb[0] == 1))
        if q[:2] == qb[:2] and gq is not None:
            operands.append((("diagonal", p, gq), t + lq + ev[q] + ev[qb], b + (dq, "N", "N")))
        else:
            operands.append((("perambulator", p, gq, gqb), t + lq + lqb + ev[q] + ev[qb], b + (dq, dqb, "N", "N")))
    expression = ",".join(s for _, s, _ in operands) + "->" + tau
    return expression, tuple((d, shape) for d, _, shape in operands)


def _shapes(templates, dims):
    return tuple(tuple(dims[x] if isinstance(x, str) else x for x in shape) for _, shape in templates)


def _normalized(expression):
    """The expression with its indices renamed in order of first appearance."""
    names = {}
    out = []
    for ch in expression:
        if ch in ",->":
            out.append(ch)
        else:
            if ch not in names:
                names[ch] = oe.get_symbol(len(names))
            out.append(names[ch])
    return "".join(out)


def _entry(expression, shapes):
    """Contraction path, estimated cost, largest intermediate and compiled contraction of
    an expression, found once per pattern (``_normalized``) and operand shapes.

    The path finders used are deterministic, so that a contraction with the same operand
    shapes is always evaluated with the same order of floating-point operations.  For a
    sequence of time slices the shapes contain the number of time slices contracted
    together (``max_batch``, by default set by the available memory), so the last digits of
    the values can depend on it."""
    normalized = _normalized(expression)
    key = (normalized, shapes)
    entry = FACTORIZED_PATHS.get(key)
    if entry is None:
        n = len(shapes)
        optimize = "optimal" if n <= 4 else ("dp" if n <= 16 else "greedy")
        path, info = oe.contract_path(normalized, *shapes, shapes=True, optimize=optimize)
        entry = {"path": path, "cost": int(info.opt_cost), "largest": int(info.largest_intermediate),
                 "normalized": normalized, "compiled": None}
        FACTORIZED_PATHS[key] = entry
    return entry


def _path_info(expression, shapes):
    """``(path, estimated cost, largest intermediate)`` of an expression."""
    entry = _entry(expression, shapes)
    return entry["path"], entry["cost"], entry["largest"]


def _execute(expression, operands):
    """Run one contraction with its precompiled path (the hook the tests replace to
    simulate running out of memory)."""
    entry = _entry(expression, tuple(tuple(t.shape) for t in operands))
    if entry["compiled"] is None:
        entry["compiled"] = oe.contract_expression(entry["normalized"], *(tuple(t.shape) for t in operands),
                                                   optimize=entry["path"])
    return entry["compiled"](*operands)


def _choose_forms(plan, number, signature, dims, kind):
    """Among all-term, all-spin and 'term up to four spin assignments', the forms with the
    lowest estimated number of operations (ties: smallest intermediate, then that order)."""
    candidates = []
    for rule in (lambda s: "term", lambda s: "spin", lambda s: "term" if s[0] <= 4 else "spin"):
        forms = tuple("J" if s[0] == "J" else rule(s) for s in signature)
        if forms not in candidates:
            candidates.append(forms)
    best = None
    for order, forms in enumerate(candidates):
        expression, templates = plan.spec(number, signature, forms, kind)
        _, cost, largest = _path_info(expression, _shapes(templates, dims))
        rank = (cost, largest, order)
        if best is None or rank < best[0]:
            best = (rank, forms)
    return best[1]


# ======================================================================================
# input data
# ======================================================================================
def _first_tensor(table):
    if isinstance(table, dict):
        for value in table.values():
            found = _first_tensor(value)
            if found is not None:
                return found
    elif isinstance(table, (tuple, list)) and table:
        return _first_tensor(table[0])
    elif isinstance(table, torch.Tensor):
        return table
    return None


def _tensor_dtypes(table, found):
    """Add the dtypes of all tensors in ``table`` (nested dicts, tuples, lists) to ``found``."""
    if isinstance(table, torch.Tensor):
        found.add(table.dtype)
    elif isinstance(table, dict):
        for value in table.values():
            _tensor_dtypes(value, found)
    elif isinstance(table, (tuple, list)):
        for value in table:
            if isinstance(value, (torch.Tensor, dict, tuple, list)):
                _tensor_dtypes(value, found)
    return found


def _resolve_dtype(compute_dtype, tables):
    """The precision of the contractions.

    ``compute_dtype`` if given.  Otherwise the widest precision of the input data: with the
    default loaders (``cplx128=True``) that is complex128, and complex64 is used only if all
    the data were loaded as complex64.  Inputs of mixed precision are contracted in the
    wider one instead of failing."""
    if compute_dtype is not None:
        if not (isinstance(compute_dtype, torch.dtype) and compute_dtype.is_complex):
            raise TypeError(f"compute_dtype must be a complex torch dtype (e.g. torch.complex128), "
                            f"got {compute_dtype!r}")
        return compute_dtype
    dtypes = set()
    for table in tables:
        _tensor_dtypes(table, dtypes)
    if not dtypes:
        return torch.complex128
    dtype = None
    for d in sorted(dtypes, key=str):
        dtype = d if dtype is None else torch.promote_types(dtype, d)
    return dtype


class _Data:
    """Access to the perambulators and modes of one evaluation, with clear error messages.

    All tensors are handed out in the precision of the evaluation (``dtype``, see
    ``_resolve_dtype``; complex128 by default)."""

    def __init__(self, perambulators, doublets, triplets, sparse, sink, source, current, compute_dtype):
        self.perambulators = perambulators
        self.doublets = doublets
        self.triplets = triplets
        self.sparse = sparse
        self.sink, self.source, self.current = sink, source, current
        self.static = {}
        first = None
        for table in (perambulators, doublets, triplets, sparse):
            first = _first_tensor(table)
            if first is not None:
                break
        self.device = first.device if first is not None else torch.device("cpu")
        self.dtype = _resolve_dtype(compute_dtype, (perambulators, doublets, triplets, sparse))
        self.compute_dtype = self.dtype

    def convert(self, tensor):
        if tensor.dtype != self.dtype:
            return tensor.to(self.dtype)
        return tensor

    def perambulator(self, flavor, group):
        table = self.perambulators.get(flavor) if isinstance(self.perambulators, dict) else None
        if table is None:
            raise ValueError(f"The Wick diagrams contain {flavor} quark lines, but All_Perambulators[{flavor!r}] "
                             "is not given")
        try:
            return self.convert(table[group])
        except KeyError:
            raise KeyError(f"Perambulator {group!r} of the {flavor} quarks is not loaded") from None

    def mode(self, n_quarks, name, time):
        table = self.doublets if n_quarks == 2 else self.triplets
        what = "ModeDoublets" if n_quarks == 2 else "ModeTriplets"
        if table is None:
            raise ValueError(f"{what} are needed for these operators but were not given")
        key = f"{name}_t{time}"
        try:
            return self.convert(table[key])
        except KeyError:
            raise KeyError(f"{what}: {key!r} is not loaded") from None

    def _sparse_entry(self, flavor):
        entry = self.sparse.get(flavor) if isinstance(self.sparse, dict) else None
        if entry is None:
            raise ValueError(f"The Wick diagrams contain a current with {flavor} quarks, but "
                             f"all_SG_perambulators[{flavor!r}] is not given")
        return entry

    def sparse_tensor(self, flavor, group):
        try:
            return self.convert(self._sparse_entry(flavor)[0][group])
        except KeyError:
            raise KeyError(f"Sparse-grid perambulator {group!r} of the {flavor} quarks is not loaded") from None

    def geometry(self, flavor):
        return self._sparse_entry(flavor)[1]

    def dims(self, plan):
        """Eigenvector number and sparse-grid size, for the cost estimates."""
        n = None
        for table in (self.perambulators, self.doublets, self.triplets):
            first = _first_tensor(table)
            if first is not None:
                n = int(first.shape[-1])
                break
        grid = 1
        if any(layout.has_current for layout in plan.layouts):
            for flavor in ("Light", "Strange", "Charm"):
                entry = self.sparse.get(flavor) if isinstance(self.sparse, dict) else None
                if entry is not None:
                    grid = int(entry[1]["Ngrid"])
                    if n is None:
                        tensor = _first_tensor(entry[0])
                        n = int(tensor.shape[-1]) if tensor is not None else None
                    break
        return {"B": 1, "N": n if n is not None else 1, "G": grid}


# ======================================================================================
# operands
# ======================================================================================
class _Builder:
    """Operands of the clusters for the batched times ``chunk``.

    Tensors that do not depend on the batched time slice are kept for the whole evaluation
    (``data.static``), the others only for the current chunk.
    """

    def __init__(self, data, operators, kind, chunk, share):
        self.data = data
        self.operators = operators
        self.kind = kind
        self.chunk = chunk
        self.share = share
        self.dynamic = {}

    def _cached(self, dependent, key, make):
        store = self.dynamic if dependent else self.data.static
        value = store.get(key)
        if value is None:
            value = make()
            store[key] = value
        return value

    def _slice_time(self, time_slice):
        return self.data.sink if time_slice == 1 else self.data.source

    # ---------------------------------------------------------------- base tensors
    def perambulator(self, flavor, direction, dependent):
        def make():
            if dependent:
                return torch.stack([self.data.perambulator(flavor, _group(direction, t, self.data.source))
                                    for t in self.chunk])
            return self.data.perambulator(flavor, _group(direction, self.data.sink, self.data.source))
        return self._cached(dependent, ("perambulator", flavor, direction), make)

    def mode(self, n_quarks, name, time_slice, dependent):
        def make():
            if dependent:
                return torch.stack([self.data.mode(n_quarks, name, t) for t in self.chunk])
            return self.data.mode(n_quarks, name, self._slice_time(time_slice))
        return self._cached(dependent, ("mode", n_quarks, name, time_slice), make)

    def terms(self, operator, dependent):
        def make():
            blocks = []
            for group in operator.groups:
                total = None
                for coefficient, name in group:
                    product = self.mode(operator.n_quarks, name, operator.time_slice, dependent) * coefficient
                    total = product if total is None else total + product
                blocks.append(total)
            stacked = torch.stack(blocks)
            if operator.time_slice == 0:
                stacked = stacked.conj().resolve_conj()
            return stacked
        return self._cached(dependent, ("terms", operator.index), make)

    def dense(self, operator, dependent):
        def make():
            terms = self.terms(operator, dependent)
            dense = terms.new_zeros((4, 4) + tuple(terms.shape[1:]))
            index = torch.as_tensor(operator.spins, dtype=torch.long, device=terms.device)
            dense[index[:, 0], index[:, 1]] = terms
            return dense
        return self._cached(dependent, ("dense", operator.index), make)

    def selector(self, operator):
        def make():
            selector = torch.zeros((operator.n_groups,) + (4,) * operator.n_quarks, dtype=self.data.dtype,
                                   device=self.data.device)
            index = torch.as_tensor(operator.spins, dtype=torch.long, device=self.data.device)
            selector[(torch.arange(operator.n_groups, device=self.data.device),)
                     + tuple(index[:, q] for q in range(operator.n_quarks))] = 1
            return selector
        return self._cached(False, ("selector", operator.index), make)

    def sparse(self, flavor, exchanged, time_slice, dependent):
        prefix = "ex_" if exchanged else ""

        def make():
            if dependent:
                if self.kind == "current":
                    groups = [f"{prefix}srcTime{self._slice_time(time_slice)}_snkTime{t}" for t in self.chunk]
                else:
                    groups = [f"{prefix}srcTime{t}_snkTime{self.data.current}" for t in self.chunk]
                return torch.stack([self.data.sparse_tensor(flavor, g) for g in groups])
            return self.data.sparse_tensor(
                flavor, f"{prefix}srcTime{self._slice_time(time_slice)}_snkTime{self.data.current}")
        return self._cached(dependent, ("sparse", flavor, exchanged, time_slice), make)

    def current(self, operator, like):
        def make():
            gamma = torch.zeros((4, 4), dtype=like.dtype, device=like.device)
            for (s0, s1), group in zip(operator.spins.tolist(), operator.groups):
                gamma[s0, s1] = sum(c for c, _ in group)
            return gamma
        return self._cached(False, ("current", operator.index, str(like.dtype)), make)

    def phase(self, operator, flavor, like, dependent):
        geometry = self.data.geometry(flavor)

        def one(time):
            return TorchPhase([operator.momentum], geometry["Momentum_offsets"][time], geometry["Momentum_onshell"],
                              like.device, like.dtype, geometry["Ngrid"])

        def make():
            if dependent:
                return torch.stack([one(t) for t in self.chunk])
            return one(self.data.current)
        return self._cached(dependent, ("phase", operator.index, flavor, str(like.dtype)), make)

    # --------------------------------------------------------------- cluster operands
    def operands(self, layout, operator_numbers, templates):
        operators = [self.operators[n] for n in operator_numbers]
        out = []
        sparse_like = {}
        for descriptor, template in templates:
            dependent = "B" in template
            what = descriptor[0]
            if what == "terms":
                out.append(self.terms(operators[descriptor[1]], dependent))
            elif what == "dense":
                out.append(self.dense(operators[descriptor[1]], dependent))
            elif what == "selector":
                out.append(self.selector(operators[descriptor[1]]))
            elif what in ("perambulator", "diagonal"):
                out.append(self._gathered(layout, operators, descriptor, dependent))
            elif what == "sparse":
                tensor = self._gathered(layout, operators, descriptor, dependent)
                out.append(tensor)
                q, qb, _ = layout.perambulators[descriptor[1]]
                sparse_like.setdefault(q[:2] if q[0] == 2 else qb[:2], tensor)
            else:
                out.append(None)  # currents and phases, below (they need the sparse-grid dtype)
        for k, (descriptor, template) in enumerate(templates):
            if out[k] is not None:
                continue
            j = descriptor[1]
            h = layout.hadrons[j]
            like = sparse_like[h]
            if descriptor[0] == "current":
                out[k] = self.current(operators[j], like)
            else:
                out[k] = self.phase(operators[j], layout.current_flavor[h], like, "B" in template)
        return out

    def _gathered(self, layout, operators, descriptor, dependent):
        what, p = descriptor[0], descriptor[1]
        q, qb, flavor = layout.perambulators[p]
        # The tensor depends on the perambulator (flavour, time slices and quark numbers of its
        # ends) and on the operators it is gathered on, not on the cluster it belongs to: the
        # key must not contain numbers that refer to positions within a cluster.
        gathered_on = tuple(None if g is None else operators[g].index for g in descriptor[2:])
        key = ("gathered", what, flavor, q[0], q[2], qb[0], qb[2], gathered_on)
        if self.share:
            store = self.dynamic if dependent else self.data.static
            hit = store.get(key)
            if hit is not None:
                return hit
        axis = 1 if dependent else 0
        if what == "sparse":
            exchanged = qb[0] == 2
            other = q if exchanged else qb
            tensor = self.sparse(flavor, exchanged, other[0], dependent)
            gather = descriptor[2] if exchanged else descriptor[3]
            if gather is not None:
                index = operators[gather].spin_index(other[2], tensor.device)
                tensor = tensor.index_select(axis if exchanged else axis + 1, index)
        else:
            tensor = self.perambulator(flavor, (q[0], qb[0]), dependent)
            if what == "diagonal":
                op = operators[descriptor[2]]
                iq, iqb = op.spin_index(q[2], tensor.device), op.spin_index(qb[2], tensor.device)
                tensor = tensor[:, iq, iqb] if dependent else tensor[iq, iqb]
            else:
                if descriptor[2] is not None:
                    tensor = tensor.index_select(axis, operators[descriptor[2]].spin_index(q[2], tensor.device))
                if descriptor[3] is not None:
                    tensor = tensor.index_select(axis + 1,
                                                 operators[descriptor[3]].spin_index(qb[2], tensor.device))
        if self.share:
            store = self.dynamic if dependent else self.data.static
            store[key] = tensor
        return tensor


# ======================================================================================
# contractions
# ======================================================================================
_OOM_TYPES = tuple(t for t in (MemoryError, getattr(torch.cuda, "OutOfMemoryError", None),
                               getattr(torch, "OutOfMemoryError", None)) if t is not None)
_OOM_MESSAGES = ("out of memory", "can't allocate", "cannot allocate", "not enough memory", "failed to allocate")


def is_out_of_memory(error):
    """Whether ``error`` reports that memory ran out (CUDA, MPS or CPU)."""
    if isinstance(error, _OOM_TYPES):
        return True
    if isinstance(error, RuntimeError):
        message = str(error).lower()
        return any(m in message for m in _OOM_MESSAGES)
    return False


def _release_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _contract(expression, operands, allow_slicing):
    """One contraction; if memory runs out and ``allow_slicing``, as a sum of slices."""
    try:
        return _execute(expression, operands)
    except Exception as error:
        if not (allow_slicing and is_out_of_memory(error)):
            raise
    _release_memory()
    return _contract_sliced(expression, operands)


def _contract_sliced(expression, operands):
    """The contraction as a sum of two halves of its largest summed index (recursively)."""
    inputs, output = expression.split("->")
    inputs = inputs.split(",")
    sizes = {}
    for subscript, tensor in zip(inputs, operands):
        for letter, size in zip(subscript, tensor.shape):
            sizes[letter] = size
    summed = [(size, letter) for letter, size in sizes.items() if letter not in output and size > 1]
    if not summed:
        raise RuntimeError("Contraction failed, although minimal operations were performed")
    size, letter = max(summed)
    half = size // 2
    total = None
    for start, length in ((0, half), (half, size - half)):
        parts = []
        for subscript, tensor in zip(inputs, operands):
            if letter in subscript:
                tensor = tensor.narrow(subscript.index(letter), start, length)
            parts.append(tensor)
        value = _contract(expression, parts, True)
        total = value if total is None else total + value
    return total


# ======================================================================================
# evaluation
# ======================================================================================
def _memory_budget(device, memory_limit):
    if memory_limit is not None:
        return int(memory_limit)
    if device.type == "cuda":
        try:
            free, _ = torch.cuda.mem_get_info(device)
            return int(0.6 * free)
        except Exception:  # pragma: no cover
            pass
    try:
        import psutil

        return int(0.5 * psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        return int(0.5 * os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 4 * 2**30


def _elements(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def _chunk_size(plan, specs, dynamic, dims, n_batch, data, max_batch, memory_limit):
    """Number of batched time slices evaluated together."""
    if max_batch is not None:
        if int(max_batch) < 1:
            raise ValueError("max_batch must be at least 1")
        return min(int(max_batch), n_batch)
    if n_batch == 1 or not dynamic:
        return n_batch
    # per batched time slice: the tensors kept for a chunk, plus the largest cluster
    # (its batched operands and twice its largest intermediate)
    base, largest = {}, 0
    for uid in dynamic:
        number, ops, expression, templates = specs[uid]
        shapes = _shapes(templates, dims)
        operands = sum(_elements(s) for (_, t), s in zip(templates, shapes) if "B" in t)
        largest = max(largest, operands + 2 * _path_info(expression, shapes)[2])
        layout = plan.layouts[number]
        for (descriptor, template), shape in zip(templates, shapes):
            if "B" not in template:
                continue
            what = descriptor[0]
            if what in ("perambulator", "diagonal"):
                q, qb, flavor = layout.perambulators[descriptor[1]]
                base[("perambulator", flavor, q[0], qb[0])] = 16 * dims["N"] ** 2
            elif what == "sparse":
                q, qb, flavor = layout.perambulators[descriptor[1]]
                base[("sparse", flavor, q[0], qb[0])] = 16 * dims["G"] * 3 * dims["N"]
            else:  # operator tensors (with their modes) and phases
                base[(what, ops[descriptor[1]])] = 2 * _elements(shape)
    per_time = (sum(base.values()) + largest) * torch.empty((), dtype=data.dtype).element_size() * 1.5
    budget = _memory_budget(data.device, memory_limit)
    return int(max(1, min(n_batch, budget // max(per_time, 1))))


def _combine(plan, combis, uid_table, values, size, device, dtype):
    """``sum_c F_c sum_d f_d prod_{clusters of d} value`` for every batched time."""
    if not plan.diagrams:
        return torch.zeros(size, dtype=dtype, device=device)
    n_uid = len(values)
    table = torch.ones((n_uid + 1, size), dtype=dtype, device=device)
    for uid, value in enumerate(values):
        table[uid] = value.to(dtype)
    longest = max(len(m) for _, m in plan.diagrams)
    members = np.full((len(plan.diagrams), longest), uid_table.shape[1], dtype=np.int64)
    for d, (_, m) in enumerate(plan.diagrams):
        members[d, : len(m)] = m
    extended = np.concatenate([uid_table, np.full((uid_table.shape[0], 1), n_uid, dtype=np.int64)], axis=1)
    f = torch.tensor([factor for factor, _ in plan.diagrams], dtype=dtype, device=device)
    F = torch.tensor([factor for factor, _ in combis], dtype=dtype, device=device)
    step = max(1, _COMBINE_BYTES // max(1, len(plan.diagrams) * size * 16 * 3))
    total = torch.zeros(size, dtype=dtype, device=device)
    for start in range(0, extended.shape[0], step):
        # (terms of this block, diagrams, clusters per diagram)
        block = torch.as_tensor(extended[start: start + step][:, members], device=device)
        product = table[block[:, :, 0]]
        for k in range(1, longest):
            product = product * table[block[:, :, k]]
        per_term = (product * f[None, :, None]).sum(dim=1)
        total = total + (per_term * F[start: start + step, None]).sum(dim=0)
    return total


def _lexicographic_min(rows):
    """Row-wise lexicographic minimum over axis 1 of an integer array ``(n, m, k)``."""
    best = rows[:, 0, :]
    index = np.arange(rows.shape[0])
    for m in range(1, rows.shape[1]):
        other = rows[:, m, :]
        differs = other != best
        first = differs.argmax(axis=1)
        smaller = differs.any(axis=1) & (other[index, first] < best[index, first])
        best = np.where(smaller[:, None], other, best)
    return best


def _distinct_clusters(plan, combis):
    """Which clusters of which products of operators have to be evaluated.

    Returns ``(uid_table, recipes)``: ``uid_table[c, n]`` is the number of the distinct
    evaluation that gives cluster ``n`` of product ``c``; ``recipes[uid]`` is
    ``(cluster number, operator numbers of its hadrons)`` of one representative.

    Two clusters have the same value if they are equal up to a relabelling of the hadrons
    within their time slices (same class, see ``FactorizedPlan``) and carry the same
    operators in the canonical order of the class.  Among the relabellings that reach the
    canonical topology, the lexicographically smallest sequence of operator numbers is
    used, so the comparison does not depend on how the hadrons happen to be numbered.
    """
    table = np.empty((len(combis), len(plan.positions)), dtype=np.int64)
    for c, (_, positions) in enumerate(combis):
        for k, h in enumerate(plan.positions):
            try:
                table[c, k] = positions[h]
            except KeyError:
                raise ValueError(f"The Wick diagrams contain a hadron at position {h}, "
                                 "but no operator is given for it") from None
    n_terms = len(combis)
    uid_table = np.empty((n_terms, len(plan.layouts)), dtype=np.int64)
    recipes = []
    if not _REUSE_CLUSTERS:  # every cluster of every product separately (tests only)
        for c in range(n_terms):
            for number in range(len(plan.layouts)):
                uid_table[c, number] = len(recipes)
                recipes.append((number, tuple(table[c, plan.columns[number]].tolist())))
        return uid_table, recipes
    for numbers in plan.classes.values():
        rows = np.concatenate([_lexicographic_min(table[:, plan.orders[number]]) for number in numbers])
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        inverse = np.asarray(inverse).reshape(len(numbers), n_terms)
        base = len(recipes)
        for index in first:
            number, c = numbers[index // n_terms], index % n_terms
            recipes.append((number, tuple(table[c, plan.columns[number]].tolist())))
        for m, number in enumerate(numbers):
            uid_table[:, number] = base + inverse[m]
    return uid_table, recipes


def evaluate(hadrons_map, path, sub_path, sink_time, source_time, current_time, perambulators, doublets,
             triplets, sparse, max_batch=None, memory_limit=None, share_intermediates=False, compute_dtype=None):
    """Values of a correlator: a numpy array with one entry per batched time slice.

    ``hadrons_map`` is ``PyCorrTorch.Hadrons_Map``: ``{name: {"Hadrons": [...], "Factor": c}}``.
    Exactly one of ``sink_time`` / ``current_time`` may be a sequence of time slices.
    """
    if perambulators is None:
        raise ValueError("The perambulators_dicts must be forwarded to TorchTractor as All_Perambulators = ...")
    if doublets is None and triplets is None:
        raise ValueError("TorchTractor must take as argument at least a ModeDoublet or a ModeTriplet. One or both "
                         "of the following arguments are missing: ModeDoublets = ..., ModeTriplets = ...")
    if _is_sequence(source_time):
        raise ValueError("SourceTime must be a single time slice")
    kind, times, _ = batch_times(sink_time, current_time)
    sink = None if kind == "sink" else _time(sink_time, "SinkTime")
    current = None if kind == "current" else _time(current_time, "current_time")
    source = _time(source_time, "SourceTime")
    plan = get_plan(path, sub_path)
    data = _Data(perambulators, doublets, triplets, sparse, sink, source, current, compute_dtype)
    registry = _Registry()

    # the products of single-hadron operators and their factors
    combis = []
    for combi in hadrons_map.values():
        positions = {}
        for hadron in combi["Hadrons"]:
            position = hadron.getHadron_Position()
            if position in positions:
                raise ValueError(f"Two operators at hadron position {position}")
            positions[position] = registry.add(hadron)
        combis.append((complex(np.asarray(combi["Factor"]).item()), positions))
    operators = registry.operators

    # the distinct clusters to evaluate
    uid_table, recipes = _distinct_clusters(plan, combis)

    # form, expression and operands of every distinct cluster
    dims = data.dims(plan)
    specs = []
    for number, ops in recipes:
        layout = plan.layouts[number]
        signature = []
        for h, o in zip(layout.hadrons, ops):
            op = operators[o]
            if h[0] == 2:
                signature.append(("J", op.momentum != (0, 0, 0)))
            else:
                if op.n_quarks != len(layout.quarks[h]):
                    raise ValueError(f"The operator at {h} has {op.n_quarks} quarks, the Wick diagrams "
                                     f"{len(layout.quarks[h])}")
                signature.append((op.n_groups, op.n_quarks))
        signature = tuple(signature)
        forms = plan.forms(number, signature, dims, kind)
        expression, templates = plan.spec(number, signature, forms, kind)
        specs.append((number, ops, expression, templates))
    dynamic = [uid for uid, (number, _, _, _) in enumerate(specs) if plan.layouts[number].depends(kind)]
    static = sorted(set(range(len(specs))) - set(dynamic))

    n_batch = len(times)
    chunk = _chunk_size(plan, specs, dynamic, dims, n_batch, data, max_batch, memory_limit)
    combine_dtype = torch.complex64 if data.device.type == "mps" else torch.complex128
    context = oe.shared_intermediates if share_intermediates else contextlib.nullcontext

    values = [None] * len(specs)
    builder = _Builder(data, operators, kind, None, share_intermediates)
    with context():
        for uid in static:
            number, ops, expression, templates = specs[uid]
            operands = builder.operands(plan.layouts[number], ops, templates)
            values[uid] = _contract(expression, operands, True)

    results, start, chunks = [], 0, 0
    while start < n_batch:
        size = min(chunk, n_batch - start)
        part = times[start: start + size]
        builder = _Builder(data, operators, kind, part, share_intermediates)
        try:
            with context():
                for uid in dynamic:
                    number, ops, expression, templates = specs[uid]
                    operands = builder.operands(plan.layouts[number], ops, templates)
                    values[uid] = _contract(expression, operands, size == 1)
            results.append(_combine(plan, combis, uid_table, values, size, data.device, combine_dtype))
        except Exception as error:
            if size == 1 or not is_out_of_memory(error):
                raise
            del builder
            _release_memory()
            chunk = max(1, size // 2)
            log.info("Out of memory with %d time slices at once; continuing with %d", size, chunk)
            continue
        start += size
        chunks += 1
    total = torch.cat(results) if results else torch.zeros(0, dtype=combine_dtype)

    last_stats.clear()
    last_stats.update(
        clusters=len(plan.layouts),
        diagrams=len(plan.diagrams),
        terms=len(combis),
        operators=len(operators),
        cluster_instances=len(combis) * len(plan.layouts),
        cluster_evaluations=len(specs),
        batch=n_batch,
        chunk=chunk,
        chunks=chunks,
        forms={f: sum(1 for (n, o, e, t) in specs for d, _ in t if d[0] == f) for f in ("terms", "dense", "selector")},
        dtype=data.dtype,
    )
    log.debug("factorized engine: %s", last_stats)
    return total.cpu().numpy().astype(np.complex128)
