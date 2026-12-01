"""Correlator of general (single- and multi-hadron) operators."""

import numpy as np

from ..logs import get_logger
from . import factorized
from .helpers import combine_all
from .settings import resolve_engine
from .single import PyCorrTorch_SingleCor

log = get_logger(__name__)


class PyCorrTorch:
    """Correlation function of hadron operators in the distillation (LapH) framework.

    Parameters
    ----------
    SinkTime, SourceTime, current_time
        time slices of the sink, the source and (for three-point functions) the current.
        ``SinkTime`` or ``current_time`` may also be a sequence of time slices: all of them
        are then evaluated at once and ``TorchTractor`` returns one value per time slice.
    Hadrons
        list with one operator per time slice (``Hadron``, ``TwoHadron``, ``ThreeHadron``),
        e.g. ``[sink_operator, source_operator]``.
    Path_Wicktract, Wick_subpath
        HDF5 file with the Wick diagrams of the correlator and, optionally, the group
        inside it.
    engine
        ``"factorized"`` or ``"stacked"`` (see ``pytortractor.contraction.settings``);
        default: ``pytortractor.get_default_engine()``.

    Multi-hadron operators are linear combinations of products of single-hadron
    operators.  ``Hadrons_Map`` lists all products appearing in the correlator,

        {'combi_0': {'Hadrons': [...], 'Factor': c_0}, 'combi_1': {...}, ...}

    and ``TorchTractor`` sums their correlators.
    """

    def __init__(
        self,
        SinkTime=None,
        SourceTime=None,
        current_time=None,
        Hadrons=None,
        Path_Wicktract=None,
        Wick_subpath=None,
        engine=None,
    ):
        self.SinkTime = SinkTime
        self.SourceTime = SourceTime
        self.current_time = current_time
        self.Path_Wicktract = Path_Wicktract
        self.Wick_subpath = Wick_subpath
        self.engine = None if engine is None else resolve_engine(engine)

        Decomposed_Hadrons = Hadrons[0]
        for hdrn in Hadrons[1:]:
            Decomposed_Hadrons *= hdrn
        self.Hadrons_Map = Decomposed_Hadrons

    def TorchTractor(
        self,
        All_Perambulators=None,
        ModeDoublets=None,
        ModeTriplets=None,
        all_SG_perambulators=None,
        **options,
    ):
        """Value of the correlator for the given perambulators and modes.

        ``All_Perambulators`` and ``all_SG_perambulators`` are dictionaries
        ``{'Light': ..., 'Strange': ..., 'Charm': ...}`` of the objects returned by
        ``PyTor_Perambulator`` / ``PyTor_SG_Perambulator``; ``ModeDoublets`` and
        ``ModeTriplets`` are the dictionaries returned by ``PyTor_MDoublet`` /
        ``PyTor_MTriplet``.

        Returns a complex number, or a numpy array with one value per time slice if
        ``SinkTime`` or ``current_time`` is a sequence.

        Options of the factorized engine (keyword arguments):

        ``max_batch``            at most this many time slices of a sequence at once
                                 (default: as many as fit into memory)
        ``memory_limit``         memory in bytes the evaluation may use for a chunk of
                                 time slices (default: 60 % of the free GPU memory, or
                                 half of the available RAM)
        ``share_intermediates``  reuse intermediate products between clusters (faster,
                                 needs more memory; default ``False``)
        ``compute_dtype``        e.g. ``torch.complex128`` to contract complex64 data in
                                 double precision, or ``torch.complex64`` to contract
                                 complex128 data in single precision (default: the data
                                 type of the data)
        """
        engine = resolve_engine(self.engine)
        if factorized._is_sequence(self.SourceTime):
            raise ValueError("SourceTime must be a single time slice")
        kind, times, batched = factorized.batch_times(self.SinkTime, self.current_time)
        unknown = sorted(set(options) - set(factorized.OPTIONS))
        if unknown:
            raise TypeError(f"Unknown option(s) {unknown}; available: {list(factorized.OPTIONS)}")
        if engine == "stacked":
            # options at their default values (None / False) change nothing
            used = sorted(name for name, value in options.items() if value is not None and value is not False)
            if used:
                raise TypeError(f"Option(s) {used} need engine='factorized'")
            if not batched:
                value = self._stacked(self.SinkTime, self.current_time, All_Perambulators, ModeDoublets,
                                      ModeTriplets, all_SG_perambulators)
            else:
                value = np.array(
                    [self._stacked(t if kind == "sink" else self.SinkTime, t if kind == "current" else
                                   self.current_time, All_Perambulators, ModeDoublets, ModeTriplets,
                                   all_SG_perambulators) for t in times],
                    dtype=np.complex128,
                )
        else:
            values = factorized.evaluate(
                self.Hadrons_Map,
                self.Path_Wicktract,
                self.Wick_subpath,
                self.SinkTime,
                self.SourceTime,
                self.current_time,
                All_Perambulators,
                ModeDoublets,
                ModeTriplets,
                all_SG_perambulators,
                **options,
            )
            value = values if batched else complex(values[0])
        log.info("One Complete Correlator Done")
        return value

    def _stacked(self, sink_time, current_time, All_Perambulators, ModeDoublets, ModeTriplets,
                 all_SG_perambulators):
        """The correlator with the stacked engine (``PyCorrTorch_SingleCor`` per product)."""
        final_result = 0.0
        for combi in self.Hadrons_Map:
            hadrons = self.Hadrons_Map[combi]["Hadrons"]
            num_Factor = self.Hadrons_Map[combi]["Factor"]
            do_contration0 = PyCorrTorch_SingleCor(
                SinkTime=sink_time,
                SourceTime=self.SourceTime,
                current_time=current_time,
                Hadrons=hadrons,
                Path_Wicktract=self.Path_Wicktract,
                Wick_subpath=self.Wick_subpath,
            )
            do_contration1 = do_contration0.TorchTractor_SingleCor(
                All_Perambulators=All_Perambulators,
                ModeDoublets=ModeDoublets,
                ModeTriplets=ModeTriplets,
                all_SG_perambulators=all_SG_perambulators,
            )
            do_contration2 = combine_all(do_contration1)
            res = do_contration2 * num_Factor
            final_result += res
        return final_result
