"""Correlator of general (single- and multi-hadron) operators."""

from .helpers import combine_all
from .single import PyCorrTorch_SingleCor


class PyCorrTorch:
    """Correlation function of hadron operators in the distillation (LapH) framework.

    Parameters
    ----------
    SinkTime, SourceTime, current_time
        time slices of the sink, the source and (for three-point functions) the current.
    Hadrons
        list with one operator per time slice (``Hadron``, ``TwoHadron``, ``ThreeHadron``),
        e.g. ``[sink_operator, source_operator]``.
    Path_Wicktract, Wick_subpath
        HDF5 file with the Wick diagrams of the correlator and, optionally, the group
        inside it.

    Multi-hadron operators are linear combinations of products of single-hadron
    operators.  ``Hadrons_Map`` lists all products appearing in the correlator,

        {'combi_0': {'Hadrons': [...], 'Factor': c_0}, 'combi_1': {...}, ...}

    and ``TorchTractor`` sums their correlators (``PyCorrTorch_SingleCor``).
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
        self.Path_Wicktract = Path_Wicktract
        self.Wick_subpath = Wick_subpath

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
    ):
        """Value of the correlator for the given perambulators and modes.

        ``All_Perambulators`` and ``all_SG_perambulators`` are dictionaries
        ``{'Light': ..., 'Strange': ..., 'Charm': ...}`` of the objects returned by
        ``PyTor_Perambulator`` / ``PyTor_SG_Perambulator``; ``ModeDoublets`` and
        ``ModeTriplets`` are the dictionaries returned by ``PyTor_MDoublet`` /
        ``PyTor_MTriplet``.
        """
        final_result = 0.0
        for i, combi in enumerate(self.Hadrons_Map):
            hadrons = self.Hadrons_Map[combi]["Hadrons"]
            num_Factor = self.Hadrons_Map[combi]["Factor"]
            do_contration0 = PyCorrTorch_SingleCor(
                SinkTime=self.SinkTime,
                SourceTime=self.SourceTime,
                current_time=self.current_time,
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
        print("One Complete Correlator Done")
        return final_result
