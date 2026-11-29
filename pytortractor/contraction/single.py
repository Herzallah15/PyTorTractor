"""Correlator of one product of single-hadron operators."""

import opt_einsum as oe
import torch

from ..operators.explicit import Final_Perambulator_Container
from ..operators.hadron import hadron_info_multiplier
from . import cache
from .helpers import co_to_Hadorn_co, hdrn_type, pick_combis
from .paths import SEARCHED_PATHS, NormalizePattern, default_path
from .plan import compile_cluster, run_cluster

_OUT_OF_MEMORY = (RuntimeError, MemoryError, torch.cuda.OutOfMemoryError)


class _Setup:
    """Everything ``PyCorrTorch_SingleCor`` needs that is independent of the time slices.

    ``clusters``
        the clustered Wick diagrams, ``{hadrons of the cluster: {diagram numbers: topology}}``.
    ``hadron_combi_map``
        for every cluster the elemental terms (spin structures) of its hadrons.
    ``clusters_with_kies``
        ``[((cluster, diagram numbers), [mode information, explicit perambulators]), ...]``:
        each entry is one tensor contraction; the explicit perambulators hold one list
        of ``ExplicitPerambulator`` per elemental term, and the contraction is the sum
        over these terms.

    Objects of this class are shared between all correlators built from the same
    Wick-diagram file and the same hadron operators and must not be modified.
    """

    def __init__(self, Hadrons, Path_Wicktract, Wick_subpath):
        hadron_momentum_map = {}
        for hadron in Hadrons:
            hadron_momentum_map[hadron.getHadron_Position()] = tuple(hadron.getMomentum())
        self.hadron_momentum_map = hadron_momentum_map

        # Cluster the Diagrams
        self.clusters, self.WT_numerical_factors = cache.clustered_diagrams(
            Path_Wicktract, Wick_subpath
        )

        fullmap_hadrons = {}
        for one_hadron in Hadrons:
            fullmap_hadrons[one_hadron.getHadron_Position()] = one_hadron
        self.fullmap_hadrons = fullmap_hadrons

        # SpinStructure Combinations between the hadrons
        hadron_combi_map = {}
        for clstr in self.clusters:
            hadron_combi_map[clstr] = hadron_info_multiplier(
                *co_to_Hadorn_co(clstr, self.fullmap_hadrons)
            )
        self.hadron_combi_map = hadron_combi_map

        # Sort the hadrons to baryons and mesons so later it becomes easier to extract MT and MD
        hadron_type_mom_map = {}
        for hdrn in Hadrons:
            hadron_type_mom_map[hdrn.getHadron_Position()] = {
                "T": hdrn_type(hdrn.getHadron_Type()),
                "P": hdrn.getMomentum_Value(),
            }
        self.hadron_type_mom_map = hadron_type_mom_map

        # Split each cluster into its explicit spin combinations
        clusters_with_kies = []
        for outer_key, inner_dict in self.clusters.items():
            for inner_key, prpm_container in inner_dict.items():
                final_container = Final_Perambulator_Container(
                    prpm_container, pick_combis(prpm_container.getHadrons(), self.hadron_combi_map)
                )
                clusters_with_kies.append(
                    (
                        (outer_key, inner_key),
                        [
                            final_container.getModeInfos(),
                            final_container.getExplicit_Perambulator_Containers(),
                        ],
                    )
                )
        self.clusters_with_kies = clusters_with_kies
        self._cluster_plans = [None] * len(clusters_with_kies)

    def cluster_plan(self, number):
        """Compiled description of contraction ``number`` (built on first use)."""
        plan = self._cluster_plans[number]
        if plan is None:
            full_cluster = self.clusters_with_kies[number]
            all_cluter_info = full_cluster[1][1]
            all_Modes_Paths = full_cluster[1][0]["MDT_Info"]
            mode_indices = ",".join(full_cluster[1][0]["Mode_Index_Info"])
            plan = compile_cluster(
                Full_Cluster=all_cluter_info,
                All_Mode_Info=all_Modes_Paths,
                Mode_Unsplitted_Index=mode_indices,
                Hadron_Momenta=self.hadron_momentum_map,
            )
            self._cluster_plans[number] = plan
        return plan


def _setup_for(Hadrons, Path_Wicktract, Wick_subpath):
    """The (cached) time-independent part of a correlator."""
    key = cache.setup_key(Hadrons, Path_Wicktract, Wick_subpath)
    if key is None:
        return _Setup(Hadrons, Path_Wicktract, Wick_subpath)
    setup = cache.SETUPS.get(key)
    if setup is None:
        setup = _Setup(Hadrons, Path_Wicktract, Wick_subpath)
        cache.SETUPS.put(key, setup)
    return setup


class PyCorrTorch_SingleCor:
    """Correlator of single-hadron operators with definite spin/displacement structure.

    Parameters
    ----------
    SinkTime, SourceTime, current_time
        time slices of the sink, the source and (for three-point functions) the current.
    Hadrons
        list of ``Hadron`` objects, one per hadron of the correlator.
    Path_Wicktract, Wick_subpath
        HDF5 file with the Wick diagrams and, optionally, the group inside it.

    The bookkeeping that does not depend on the time slices is shared between all
    instances with the same diagrams and hadrons, so creating one instance per time
    slice is cheap.
    """

    def __init__(
        self,
        SinkTime=None,
        SourceTime=None,
        current_time=None,
        Hadrons=None,
        Path_Wicktract=None,
        Wick_subpath=None,
    ):
        self.SinkTime = SinkTime
        self.SourceTime = SourceTime
        self.current_time = current_time
        self.Hadrons = Hadrons
        self.Path_Wicktract = Path_Wicktract
        self.Wick_subpath = Wick_subpath
        self._path_cache = SEARCHED_PATHS
        self._failed_patterns = set()

        self._setup = _setup_for(self.Hadrons, self.Path_Wicktract, self.Wick_subpath)
        self.hadron_momentum_map = self._setup.hadron_momentum_map
        self.clusters = self._setup.clusters
        self.WT_numerical_factors = self._setup.WT_numerical_factors
        self.fullmap_hadrons = self._setup.fullmap_hadrons
        self.hadron_combi_map = self._setup.hadron_combi_map
        self.hadron_type_mom_map = self._setup.hadron_type_mom_map
        self.clusters_with_kies = self._setup.clusters_with_kies

    def TorchTractor_SingleCor(
        self,
        All_Perambulators=None,
        ModeDoublets=None,
        ModeTriplets=None,
        all_SG_perambulators=None,
    ):
        """Evaluate all tensor contractions of the correlator.

        Returns ``(results, factors)``: one ``((cluster, diagram numbers), value)`` per
        contraction and the numerical factors of the Wick diagrams; ``combine_all``
        turns the pair into the value of the correlator.
        """
        if All_Perambulators is None:
            raise ValueError(
                "The perambulators_dicts must be forwarded to TorchTractor as All_Perambulators = ..."
            )
        if (ModeDoublets is None) and (ModeTriplets is None):
            er = "TorchTractor must take as argument at least a ModeDoublet or a ModeTriplet."
            raise ValueError(
                f"{er} One or both of the following arguments are missing: ModeDoublets = ..., ModeTriplets = ... "
            )
        clusters_with_kies_copy = []
        for number, full_cluster in enumerate(self.clusters_with_kies):
            Ps_indices, Mode_Indices, Stacked_Ps, Stacked_Ms = run_cluster(
                self._setup.cluster_plan(number),
                snktime=self.SinkTime,
                srctime=self.SourceTime,
                current_time=self.current_time,
                Prmbltr=All_Perambulators,
                ModeD=ModeDoublets,
                ModeT=ModeTriplets,
                all_SG_perambulators=all_SG_perambulators,
            )
            res = self._contract(Mode_Indices, Ps_indices, Stacked_Ms, Stacked_Ps)
            clusters_with_kies_copy.append((full_cluster[0], res))
            del Stacked_Ms
            del Stacked_Ps
        return clusters_with_kies_copy, self.WT_numerical_factors

    def _contract(self, Mode_Indices, Ps_indices, Stacked_Ms, Stacked_Ps):
        """Sum of one cluster over all elemental terms."""
        expression = f"{Mode_Indices},{Ps_indices}->{Ps_indices[:2]}"
        n_tensors = len(Stacked_Ms) + len(Stacked_Ps)
        device = Stacked_Ps[0].device
        if n_tensors <= 8:
            path = default_path(expression, [*Stacked_Ms, *Stacked_Ps])
            return oe.contract(expression, *Stacked_Ms, *Stacked_Ps, optimize=path).sum()

        # Large contraction: search for a good path once per pattern
        normalized_pattern = NormalizePattern(Mode_Indices, Ps_indices, Ps_indices[:2])
        shapes = tuple([tuple(t.shape) for t in [*Stacked_Ms, *Stacked_Ps]])
        cache_key = f"{normalized_pattern}_{shapes}"
        if cache_key not in self._path_cache and cache_key not in self._failed_patterns:
            path_info = oe.contract_path(
                expression, *Stacked_Ms, *Stacked_Ps, optimize="random-greedy-128"
            )
            self._path_cache[cache_key] = path_info[0]
        if cache_key not in self._failed_patterns:
            try:
                path = self._path_cache[cache_key]
                return oe.contract(expression, *Stacked_Ms, *Stacked_Ps, optimize=path).sum()
            except _OUT_OF_MEMORY:
                self._failed_patterns.add(cache_key)
        # Not enough memory for the contraction in one go
        return self._contract_in_chunks(expression, Stacked_Ms, Stacked_Ps, device)

    @staticmethod
    def _contract_in_chunks(expression, Stacked_Ms, Stacked_Ps, device):
        """Contract slice by slice of the two stacking indices, halving the slices until
        the pieces fit into memory."""
        chunk_1_achieved = False
        Ny = Stacked_Ms[0].shape[0]
        Nz = Stacked_Ps[0].shape[1]
        chunk_size_y = Ny
        chunk_size_z = Nz
        while True:
            if chunk_size_y == 1 and chunk_size_z == 1:
                chunk_1_achieved = True
            try:
                res = torch.tensor(0, device=device, dtype=Stacked_Ms[0].dtype)
                for i in range(0, Ny, chunk_size_y):
                    i_end = min(i + chunk_size_y, Ny)
                    for j in range(0, Nz, chunk_size_z):
                        j_end = min(j + chunk_size_z, Nz)
                        Ms_chunk = []
                        for mode_tensor in Stacked_Ms:
                            if mode_tensor.ndim == 4:
                                chunked_mode = mode_tensor[i:i_end, :, :, :]
                            elif mode_tensor.ndim == 3:
                                chunked_mode = mode_tensor[i:i_end, :, :]
                            else:
                                raise ValueError(f"Unrecognized Mode shape: {mode_tensor.shape}")
                            Ms_chunk.append(chunked_mode)
                        Ps_chunk = []
                        for peram_tensor in Stacked_Ps:
                            if peram_tensor.ndim == 4:
                                chunked_peram = peram_tensor[i:i_end, j:j_end, :, :]
                            else:
                                raise ValueError(
                                    f"Unrecognized Perambulator shape: {peram_tensor.shape}"
                                )
                            Ps_chunk.append(chunked_peram)
                        res_chunk = oe.contract(expression, *Ms_chunk, *Ps_chunk)
                        res += res_chunk.sum()
                        del Ms_chunk, Ps_chunk
                return res
            except _OUT_OF_MEMORY:
                torch.cuda.empty_cache()
                if chunk_size_y >= chunk_size_z:
                    chunk_size_y = max(chunk_size_y // 2, 1)
                else:
                    chunk_size_z = max(chunk_size_z // 2, 1)
                if chunk_1_achieved:
                    raise RuntimeError(
                        "Contraction failed, although minimal operations were performed"
                    )
