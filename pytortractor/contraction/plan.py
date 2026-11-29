"""Tensors of one cluster of Wick diagrams.

A cluster (a connected piece of a Wick diagram) is evaluated as one einsum over

* one stack of mode doublets / triplets per hadron and
* one stack of perambulators per quark line,

where the stacks run over all elemental terms (spin structures, displacements) of the
hadron operators involved.

Which tensor goes where, which Dirac components are needed and by which coefficient
they are multiplied does not depend on the time slices. This bookkeeping is therefore
compiled once into a ``ClusterPlan`` (``compile_cluster``); ``run_cluster`` then only
picks the tensors of the requested time slices and stacks them.
"""

import torch

from ..indices import SG_Cindex_map, SG_Xindex_map, index_map, stack_index_map

# position of the time-slice label of a perambulator in the tuple returned by
# ``_time_labels``, by (time slice of the quark, time slice of the antiquark)
_TIME_LABEL = {(1, 0): 0, (0, 1): 1, (1, 1): 2, (0, 0): 3}


def stacker(P_Naive):
    return [torch.stack(list(row)) for row in zip(*P_Naive)]


def TorchPhase(MomentumTuple, CoordinateTuple0, Coordinates_Meta, Device, DType, Ngrid):
    CoordinateTuple1 = Coordinates_Meta["Coordinates"]
    P_Meta = Coordinates_Meta["Ls"]
    MomentumTuple = MomentumTuple[0]
    MomentumTuple = [2 * torch.pi * (MomentumTuple[i] / P_Meta[i]) for i in range(3)]
    grid_coordinates = []
    if Ngrid != len(CoordinateTuple1):
        raise ValueError("Failed to identiy the grid coordinates")
    for i in range(Ngrid):
        SP3 = 0j
        for k in range(3):
            SP3 += MomentumTuple[k] * (CoordinateTuple0[k] + CoordinateTuple1[i][k])
        grid_coordinates.append(SP3)
    grid_tensor = torch.tensor(grid_coordinates, device=Device, dtype=DType)
    return torch.exp(-1j * grid_tensor)


# --------------------------------------------------------------------------------------
# compiled, time-independent description
# --------------------------------------------------------------------------------------
class ContainerPlan:
    """The perambulators of one elemental term (one explicit spin combination).

    ``indices``
        einsum indices of the tensors, e.g. ``'am,nb'``.
    ``regular``
        one ``(flavor, time label, s, s_bar, type(factor), factor)`` per LapH
        perambulator.
    ``sparse_hadrons``
        one entry per current insertion; the two sparse-grid perambulators attached to
        it are contracted over colour and grid sites into a single tensor.
    """

    __slots__ = ("indices", "regular", "sparse_hadrons")

    def __init__(self, indices, regular, sparse_hadrons):
        self.indices = indices
        self.regular = regular
        self.sparse_hadrons = sparse_hadrons


class ClusterPlan:
    """All elemental terms of one cluster, grouped by identical sets of modes.

    ``groups``
        one ``(mode recipes, [ContainerPlan, ...])`` per distinct set of modes; a mode
        recipe is ``(on the sink?, 'D' or 'T', group name without the time)``.
    ``Ps_indices`` / ``Mode_Indices``
        einsum indices of the stacked perambulators / modes.
    """

    __slots__ = ("groups", "Ps_indices", "Mode_Indices")

    def __init__(self, groups, Ps_indices, Mode_Indices):
        self.groups = groups
        self.Ps_indices = Ps_indices
        self.Mode_Indices = Mode_Indices


def _numerical_factor(perambulator, seen_hadron):
    """Coefficient carried by a perambulator: the coefficient of each hadron it is
    attached to, unless an earlier perambulator of the same term carries it already."""
    num_factor = 1.0
    if perambulator.getH() not in seen_hadron:
        seen_hadron.add(perambulator.getH())
        num_factor *= perambulator.getFF_H()
    if perambulator.getH_Bar() not in seen_hadron:
        seen_hadron.add(perambulator.getH_Bar())
        num_factor *= perambulator.getFF_H_Bar()
    return num_factor


def compile_container(exp_prmp_container, Hadron_Momenta=None):
    """Time-independent description of the perambulators of one elemental term.

    ``exp_prmp_container`` is a list of ``ExplicitPerambulator``; ``Hadron_Momenta``
    maps hadron positions to momenta (only needed for current insertions).
    """
    index_terms = []
    regular = []
    seen_hadron = set()
    spars_perambulators = []
    for perambulator in exp_prmp_container:
        if (perambulator.getH()[0] in [2, 3]) or (perambulator.getH_Bar()[0] in [2, 3]):
            spars_perambulators.append(perambulator)
            continue
        num_factor = _numerical_factor(perambulator, seen_hadron)
        s, s_Bar = perambulator.getS() - 1, perambulator.getS_Bar() - 1
        Q_Info, Q_Bar_Info = perambulator.getQ(), perambulator.getQ_Bar()
        index_terms.append(index_map[Q_Info] + index_map[Q_Bar_Info])
        p_left, p_right = perambulator.getH()[0], perambulator.getH_Bar()[0]
        if (p_left, p_right) not in _TIME_LABEL:
            raise ValueError("Error in extracting perambulators from the Perambulator_Tensor_Dict")
        regular.append(
            (
                perambulator.getFlavor(),
                _TIME_LABEL[(p_left, p_right)],
                s,
                s_Bar,
                type(num_factor),
                num_factor,
            )
        )

    # perambulators attached to a current: collect the two belonging to each insertion
    sparsgrids_contracter = {}
    for perambulator in spars_perambulators:
        prmp_flavor = perambulator.getFlavor()
        num_factor = _numerical_factor(perambulator, seen_hadron)
        s, s_Bar = perambulator.getS() - 1, perambulator.getS_Bar() - 1
        Q_Info, Q_Bar_Info = perambulator.getQ(), perambulator.getQ_Bar()
        if (perambulator.getH()[0] in [2, 3]) and (perambulator.getH_Bar()[0] in [0, 1]):
            from_source = perambulator.getH_Bar()[0] == 0
            exchanged = False
            XCI_Indices = SG_Xindex_map[Q_Info] + SG_Cindex_map[Q_Info] + index_map[Q_Bar_Info]
            I_Indices = index_map[Q_Bar_Info]
            Spars_Hadron = tuple(perambulator.getH())
            P_Mom = tuple(Hadron_Momenta[perambulator.getH()])
        elif (perambulator.getH()[0] in [0, 1]) and (perambulator.getH_Bar()[0] in [2, 3]):
            from_source = perambulator.getH()[0] == 0
            exchanged = True
            XCI_Indices = SG_Xindex_map[Q_Bar_Info] + SG_Cindex_map[Q_Bar_Info] + index_map[Q_Info]
            I_Indices = index_map[Q_Info]
            Spars_Hadron = tuple(perambulator.getH_Bar())
            P_Mom = tuple(Hadron_Momenta[perambulator.getH_Bar()])
        elif (perambulator.getH()[0] == perambulator.getH_Bar()[0]) and (
            perambulator.getH()[0] in [2, 3]
        ):
            raise TypeError("Current Version does not handle loop in a current")
        else:
            raise ValueError("Failed to extract SparsGridPerambulator")
        if Spars_Hadron not in sparsgrids_contracter:
            sparsgrids_contracter[Spars_Hadron] = {
                "SparsP": [],
                "in": [],
                "out": [],
                "Momentum": set(),
                "flavor": prmp_flavor,
            }
        sparsgrids_contracter[Spars_Hadron]["SparsP"].append(
            (prmp_flavor, from_source, exchanged, s, s_Bar, type(num_factor), num_factor)
        )
        sparsgrids_contracter[Spars_Hadron]["in"].append(XCI_Indices)
        sparsgrids_contracter[Spars_Hadron]["out"].append(I_Indices)
        sparsgrids_contracter[Spars_Hadron]["Momentum"].add(P_Mom)

    sparse_hadrons = []
    for SG_P in sparsgrids_contracter:
        Pmom = list(sparsgrids_contracter[SG_P]["Momentum"])
        if len(Pmom) != 1:
            raise ValueError("Failed to access SP_Perambulator Infos")
        if {
            len(sparsgrids_contracter[SG_P]["SparsP"]),
            len(sparsgrids_contracter[SG_P]["in"]),
            len(sparsgrids_contracter[SG_P]["out"]),
        } != {2}:
            raise ValueError("Failed to access SP_Perambulator Infos")
        sprsI = sparsgrids_contracter[SG_P]["out"][0] + sparsgrids_contracter[SG_P]["out"][1]
        index_terms.append(sprsI)
        sprcCX1 = sparsgrids_contracter[SG_P]["in"][0]
        sprcCX2 = sparsgrids_contracter[SG_P]["in"][1]
        sprsCX = sprcCX1 + "," + sprcCX2
        if sprcCX1[:2] != sprcCX2[:2]:
            raise ValueError("Failed to multiply with Momentum Phase")
        Pix = sprcCX1[0]
        with_phase = Pmom[0] != (0, 0, 0)
        if with_phase:
            expression = f"{sprsCX},{Pix}->{sprsI}"
        else:
            expression = f"{sprsCX}->{sprsI}"
        sparse_hadrons.append(
            (
                sparsgrids_contracter[SG_P]["SparsP"][0],
                sparsgrids_contracter[SG_P]["SparsP"][1],
                sparsgrids_contracter[SG_P]["flavor"],
                Pmom,
                expression,
                with_phase,
            )
        )
    return ContainerPlan(",".join(index_terms), regular, sparse_hadrons)


def compile_cluster(
    Full_Cluster=None, All_Mode_Info=None, Mode_Unsplitted_Index=None, Hadron_Momenta=None
):
    """Time-independent description of one cluster.

    ``Full_Cluster``
        the explicit perambulator containers, one per elemental term.
    ``All_Mode_Info``
        the mode paths of every elemental term (same order as ``Full_Cluster``).
    ``Mode_Unsplitted_Index``
        einsum indices of the modes, e.g. ``'ab,mn'``.
    """
    # Find all Modes, which are equivalent
    unique_mode_paths = {}
    for i, path in enumerate(All_Mode_Info):
        if tuple(path) in unique_mode_paths:
            unique_mode_paths[tuple(path)].append(i)
        else:
            unique_mode_paths[tuple(path)] = [i]

    # Where the explicit expressions of the modes are to be taken from
    all_mode_recipes = []
    for unique_path in unique_mode_paths:
        mode_recipes = []
        for path in unique_path:
            if path[0] == "0":
                on_sink = False
            elif path[0] == "1":
                on_sink = True
            else:
                raise ValueError("Failed to identify sink and source times")
            if path[1] not in ("D", "T"):
                raise ValueError("Failed to identiy type of the Mode")
            mode_recipes.append((on_sink, path[1], path[3:]))
        all_mode_recipes.append(mode_recipes)

    # ... and those of the perambulators
    Ps_indices = ""
    cntr = 0
    groups = []
    for mode_recipes, unique_path in zip(all_mode_recipes, unique_mode_paths):
        containers = []
        for cluster_number in unique_mode_paths[unique_path]:
            container = compile_container(Full_Cluster[cluster_number], Hadron_Momenta)
            if cntr == 0:
                Ps_indices = container.indices
                cntr += 1
            else:
                if Ps_indices != container.indices:
                    raise ValueError("Failed to extract perambulator indices")
            containers.append(container)
        groups.append((mode_recipes, containers))

    stckng_idx1 = stack_index_map[0]
    stckng_idx2 = stack_index_map[1]
    Mode_Indices = ",".join([f"{stckng_idx1}" + i for i in Mode_Unsplitted_Index.split(",")])
    Ps_indices = ",".join([f"{stckng_idx1}{stckng_idx2}" + i for i in Ps_indices.split(",")])
    return ClusterPlan(groups, Ps_indices, Mode_Indices)


# --------------------------------------------------------------------------------------
# evaluation for given time slices
# --------------------------------------------------------------------------------------
class _Memo:
    """Tensors that were already built, so that identical ones are not built twice."""

    __slots__ = ("slices", "sparse_slices", "sparse_pairs", "phases")

    def __init__(self):
        self.slices = {}
        self.sparse_slices = {}
        self.sparse_pairs = {}
        self.phases = {}


def _time_labels(snktime, srctime):
    """Perambulator groups by (time slice of quark, time slice of antiquark), see ``_TIME_LABEL``."""
    return (
        f"srcTime{srctime}_snkTime{snktime}",
        f"srcTime{snktime}_snkTime{srctime}",
        f"srcTime{snktime}_snkTime{snktime}",
        f"srcTime{srctime}_snkTime{srctime}",
    )


def _sparse_slice(recipe, all_SG_perambulators, snktime, srctime, current_time, memo):
    tensor = memo.sparse_slices.get(recipe)
    if tensor is None:
        prmp_flavor, from_source, exchanged, s, s_Bar, _, num_factor = recipe
        htime = srctime if from_source else snktime
        if exchanged:
            time = f"ex_srcTime{htime}_snkTime{current_time}"
        else:
            time = f"srcTime{htime}_snkTime{current_time}"
        tensor = all_SG_perambulators[prmp_flavor][0][time][s, s_Bar, :, :, :] * num_factor
        memo.sparse_slices[recipe] = tensor
    return tensor


def _container_tensors(
    container,
    all_perambulators,
    all_SG_perambulators,
    snktime,
    srctime,
    current_time,
    time_labels,
    memo,
):
    """The tensors of one elemental term, in the order of ``container.indices``."""
    Prmp_Tensors = []
    for recipe in container.regular:
        tensor = memo.slices.get(recipe)
        if tensor is None:
            prmp_flavor, time_label, s, s_Bar, _, num_factor = recipe
            tensor = (
                all_perambulators[prmp_flavor][time_labels[time_label]][s, s_Bar, :, :] * num_factor
            )
            memo.slices[recipe] = tensor
        Prmp_Tensors.append(tensor)
    for first, second, flavor, Pmom, expression, with_phase in container.sparse_hadrons:
        pair_key = (first, second, flavor, Pmom[0], expression)
        tensor = memo.sparse_pairs.get(pair_key)
        if tensor is None:
            SparsP_0 = _sparse_slice(
                first, all_SG_perambulators, snktime, srctime, current_time, memo
            )
            SparsP_1 = _sparse_slice(
                second, all_SG_perambulators, snktime, srctime, current_time, memo
            )
            sparsDevice, sparsDtype = SparsP_0.device, SparsP_0.dtype
            Geomertry = all_SG_perambulators[flavor][1]
            Coordinate_Offset = Geomertry["Momentum_offsets"][current_time]
            Coordinates = Geomertry["Momentum_onshell"]
            Ngrid = Geomertry["Ngrid"]
            if with_phase:
                phase_key = (flavor, Pmom[0], sparsDevice, sparsDtype)
                phase = memo.phases.get(phase_key)
                if phase is None:
                    phase = TorchPhase(
                        Pmom, Coordinate_Offset, Coordinates, sparsDevice, sparsDtype, Ngrid
                    )
                    memo.phases[phase_key] = phase
                tensor = torch.einsum(expression, SparsP_0, SparsP_1, phase)
            else:
                tensor = torch.einsum(expression, SparsP_0, SparsP_1)
            memo.sparse_pairs[pair_key] = tensor
        Prmp_Tensors.append(tensor)
    return Prmp_Tensors


def run_cluster(
    plan,
    snktime=None,
    srctime=None,
    current_time=None,
    Prmbltr=None,
    ModeD=None,
    ModeT=None,
    all_SG_perambulators=None,
):
    """Stacked tensors of a compiled cluster for the given time slices.

    Returns ``(Ps_indices, Mode_Indices, Stacked_Ps, Stacked_Modes)``; the cluster is
    ``einsum(f'{Mode_Indices},{Ps_indices}->{Ps_indices[:2]}', *Stacked_Modes, *Stacked_Ps).sum()``.
    """
    # the explicit expressions of the modes (source modes are conjugated, once each)
    conjugated = {}
    Stacked_Modes = []
    for mode_recipes, _ in plan.groups:
        Mode_Container = []
        for on_sink, mode_type, group_name in mode_recipes:
            if on_sink:
                final_path = group_name + "_t" + str(snktime)
                if mode_type == "D":
                    Mode_Container.append(ModeD[final_path])
                else:
                    Mode_Container.append(ModeT[final_path])
            else:
                final_path = group_name + "_t" + str(srctime)
                mode = conjugated.get((mode_type, final_path))
                if mode is None:
                    if mode_type == "D":
                        mode = ModeD[final_path].conj()
                    else:
                        mode = ModeT[final_path].conj()
                    conjugated[(mode_type, final_path)] = mode
                Mode_Container.append(mode)
        Stacked_Modes.append(Mode_Container)
    Stacked_Modes = stacker(Stacked_Modes)

    # the explicit perambulators
    time_labels = _time_labels(snktime, srctime)
    Stacked_Ps = []
    for _, containers in plan.groups:
        # One memo per group of modes: the tensors it keeps alive are a subset of
        # those that have to exist anyway until the group is stacked.
        memo = _Memo()
        Mode_Container = []
        for container in containers:
            Mode_Container.append(
                _container_tensors(
                    container,
                    Prmbltr,
                    all_SG_perambulators,
                    snktime,
                    srctime,
                    current_time,
                    time_labels,
                    memo,
                )
            )
        Stacked_Ps.append(stacker(Mode_Container))
    Stacked_Ps = stacker(Stacked_Ps)
    return plan.Ps_indices, plan.Mode_Indices, Stacked_Ps, Stacked_Modes


# --------------------------------------------------------------------------------------
# one-shot interface (compile and evaluate in a single call)
# --------------------------------------------------------------------------------------
def Perambulator_Extractor(
    all_perambulators=None,
    all_SG_perambulators=None,
    exp_prmp_container=None,
    snktime=None,
    srctime=None,
    current_time=None,
    Hadron_Momenta=None,
):
    """Einsum indices and tensors of the perambulators of one elemental term."""
    container = compile_container(exp_prmp_container, Hadron_Momenta)
    Prmp_Tensors = _container_tensors(
        container,
        all_perambulators,
        all_SG_perambulators,
        snktime,
        srctime,
        current_time,
        _time_labels(snktime, srctime),
        _Memo(),
    )
    return container.indices, Prmp_Tensors


def Perambulator_Mode_Handler(
    Full_Cluster=None,
    all_SG_perambulators=None,
    All_Mode_Info=None,
    snktime=None,
    srctime=None,
    Mode_Unsplitted_Index=None,
    Prmbltr=None,
    ModeD=None,
    ModeT=None,
    current_time=None,
    Hadron_Momenta=None,
):
    """Stacked modes and perambulators of one cluster (see ``run_cluster``)."""
    plan = compile_cluster(
        Full_Cluster=Full_Cluster,
        All_Mode_Info=All_Mode_Info,
        Mode_Unsplitted_Index=Mode_Unsplitted_Index,
        Hadron_Momenta=Hadron_Momenta,
    )
    return run_cluster(
        plan,
        snktime=snktime,
        srctime=srctime,
        current_time=current_time,
        Prmbltr=Prmbltr,
        ModeD=ModeD,
        ModeT=ModeT,
        all_SG_perambulators=all_SG_perambulators,
    )
