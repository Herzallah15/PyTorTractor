"""Helpers shared by the test modules."""

from toy import quiet


def run_correlator(toy, path, hadrons, t_snk=None, t_src=0, t_cur=None, triplets=None, sub_path=None, engine=None,
                   **options):
    """Value of a correlator computed with ``PyCorrTorch`` (default engine unless ``engine`` is given)."""
    from pytortractor import PyCorrTorch

    contractor = quiet(PyCorrTorch, SinkTime=t_snk, SourceTime=t_src, current_time=t_cur, Hadrons=hadrons,
                       Path_Wicktract=path, Wick_subpath=sub_path, engine=engine)
    return quiet(contractor.TorchTractor, All_Perambulators=toy.loaded_perambs, ModeDoublets=toy.loaded_doublets,
                 ModeTriplets=toy.loaded_triplets if triplets is None else triplets,
                 all_SG_perambulators=toy.loaded_sparse, **options)


def assert_close(actual, expected, rtol=1e-11):
    scale = max(abs(expected), 1e-300)
    assert abs(actual - expected) <= rtol * scale, f"{actual} != {expected} (rel. diff {abs(actual - expected) / scale:.2e})"
