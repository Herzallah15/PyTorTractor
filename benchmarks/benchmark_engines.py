"""Time and memory of the two contraction engines on toy data.

Every (correlator, engine) pair runs in a separate process.  For each, the script reports

* the time of one (sink, source) pair, measured after a first pair (which reads and
  clusters the Wick diagrams, builds the layouts and finds the contraction paths), and
* the additional peak memory of the process beyond the toy data and the operators.

The toy data (random perambulators and mode doublets/triplets, see ``test/toy.py``) and
the Wick diagrams are generated in a temporary folder; no input files are needed.  All
tensors are complex128 (the default of the loaders).

Usage, from the repository root::

    python benchmarks/benchmark_engines.py                      # all correlators, both engines
    python benchmarks/benchmark_engines.py --cases 3pi --nev 32
    python benchmarks/benchmark_engines.py --wick-3pi WickDiagrams/3Pi_3Pi.hdf5
    python benchmarks/benchmark_engines.py --cases 3pi-terms --slow   # includes the stacked engine

Correlators (``--cases``):

``pi``         pi+ -> pi+ (single pions with four spin terms)
``pipi``       pi pi (I=1) -> pi pi (I=1), one product of single-pion operators
``3pi``        three pions -> three pions, one product of six single-pion operators
``3pi-terms``  three-pion operators with 6 terms on each side (the orderings of the
               momenta (0,0,1), (0,0,-1), (0,0,0)), i.e. 36 products; the stacked engine
               only with ``--slow`` (about 30 s of set-up and 1.4 GB per product)
``pipiN``      pi+ pi+ p -> pi+ pi+ p, one product (nucleons with eight spin terms)

The three-pion correlators use the Wick diagrams of pi+ pi+ pi+, or the file given with
``--wick-3pi`` (e.g. the 304 diagrams of ``WickDiagrams/3Pi_3Pi.hdf5``).
"""

import argparse
import itertools
import json
import os
import resource
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DIR = os.path.join(REPO_ROOT, "test")

CASES = {
    "pi": ("pi+ -> pi+", 64),
    "pipi": ("pi pi (I=1) -> pi pi (I=1)", 64),
    "3pi": ("3pi -> 3pi, one product", 16),
    "3pi-terms": ("3pi -> 3pi, 6 x 6 terms", 16),
    "pipiN": ("pi+ pi+ p -> pi+ pi+ p, one product", 16),
}
GAMMA5_SPINS = [(1, 3), (2, 4), (3, 1), (4, 2)]
MOMENTA_3PI = [(0, 0, 1), (0, 0, -1), (0, 0, 0)]
MOM_PATHS = {(0, 0, 1): "mom_ray_00+", (0, 0, -1): "mom_ray_00-", (0, 0, 0): "mom_ray_000"}


def peak_memory_mb():
    """Peak resident memory of this process so far, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


# ------------------------------------------------------------------------------ worker
def _three_pion_operator_files(directory, rng):
    """Operator files for single pions (four spin terms) and for a three-pion operator
    whose six terms are the orderings of the momenta in ``MOMENTA_3PI``."""
    import h5py
    import numpy as np

    single = os.path.join(directory, "meson_operators.h5")
    with h5py.File(single, "w") as f:
        for momentum, mom_path in MOM_PATHS.items():
            structures = np.array([[s0, s1, 0, 0, 0] for s0, s1 in GAMMA5_SPINS])
            coefficients = rng.normal(size=len(structures)) + 1j * rng.normal(size=len(structures))
            g = f.create_group(f"meson_operators/isovector_du/{mom_path}/A2m_1/SS_0")
            g["ivals"] = np.concatenate([list(structures.shape), structures.reshape(-1)])
            g["dvals"] = np.column_stack([coefficients.real, coefficients.imag]).reshape(-1)
    three = os.path.join(directory, "meson_meson_meson_operators.h5")
    rows = [sum((list(p) + [0, 1] for p in order), []) for order in itertools.permutations(MOMENTA_3PI)]
    rows = np.array(rows)
    coefficients = rng.normal(size=len(rows)) + 1j * rng.normal(size=len(rows))
    with h5py.File(three, "w") as f:
        g = f.create_group("/meson_meson_meson_operators/mom_ray_000/A1_1/S=0_00+_A2m_00-_A2m_000_A2m_0")
        g["ivals"] = np.concatenate([list(rows.shape), rows.reshape(-1)])
        g["dvals"] = np.column_stack([coefficients.real, coefficients.imag]).reshape(-1)
    return single, three


def _setup(case, directory, wick_3pi, rng):
    """``(path of the Wick diagrams, operators)``; ``PyCorrTorch`` multiplies the operators."""
    from toy import ToyOperator, Term, quiet, random_terms, write_wick_file

    from pytortractor import Hadron, ThreeHadron
    from pytortractor.wick.hadrons import bar
    from pytortractor.wick.states import Nucleon, Pion, twoHO

    def pion(position, momentum=(0, 0, 0)):
        terms = [Term(complex(rng.normal(), rng.normal()), spins) for spins in GAMMA5_SPINS]
        return ToyOperator(position, terms, momentum).hadron()

    def three_pion_diagrams():
        if wick_3pi:
            return os.path.abspath(wick_3pi)
        path = os.path.join(directory, "3pi.h5")
        state = Pion(1) * Pion(1) * Pion(1)
        write_wick_file(path, (1, state), (0, bar(Pion(1) * Pion(1) * Pion(1))))
        return path

    if case == "pi":
        path = os.path.join(directory, "pi.h5")
        write_wick_file(path, (1, Pion(1)), (0, bar(Pion(1))))
        return path, [pion((1, 0)), pion((0, 0))]
    if case == "pipi":
        op = twoHO(rep=(1, 1), I=1, I3=1, A=Pion, B=Pion)
        path = os.path.join(directory, "pipi.h5")
        write_wick_file(path, (1, op), (0, bar(twoHO(rep=(1, 1), I=1, I3=1, A=Pion, B=Pion))))
        return path, [pion((1, 0), (0, 0, 1)), pion((1, 1), (0, 0, -1)), pion((0, 0), (0, 0, 1)),
                      pion((0, 1), (0, 0, -1))]
    if case == "3pi":
        path = three_pion_diagrams()
        return path, [pion((t, i), MOMENTA_3PI[i]) for t in (1, 0) for i in range(3)]
    if case == "3pi-terms":
        path = three_pion_diagrams()
        single, three = _three_pion_operator_files(directory, rng)

        def operator(time_slice):
            pions = [Hadron(File_Info_Path=single, Hadron_Type="meson_operators", Hadron_Position=(time_slice, i),
                            Flavor="isovector_du", Momentum=MOMENTA_3PI[i], LGIrrep="A2m", Displacement="SS_0")
                     for i in range(3)]
            return quiet(ThreeHadron, File_Info_Path=three, Total_Momentum=(0, 0, 0), LGIrrep="A1_1",
                         Hadron1=pions[0], Hadron2=pions[1], Hadron3=pions[2], OpNum=0, strangeness=0)

        return path, [operator(1), operator(0)]
    if case == "pipiN":
        path = os.path.join(directory, "pipiN.h5")
        write_wick_file(path, (1, Pion(1) * Pion(1) * Nucleon(1 / 2)), (0, bar(Pion(1) * Pion(1) * Nucleon(1 / 2))))
        hadrons = []
        for t in (1, 0):
            hadrons += [pion((t, 0), (0, 0, 1)), pion((t, 1), (0, 0, -1)),
                        ToyOperator((t, 2), random_terms(rng, 8, 3), baryon=True).hadron()]
        return path, hadrons
    raise ValueError(f"unknown correlator {case!r}")


def worker(case, engine, nev, threads, wick_3pi):
    """Run one benchmark and print its result as one line of JSON."""
    sys.path[:0] = [TEST_DIR, REPO_ROOT]
    import numpy as np
    import torch
    from toy import ToyData, quiet

    from pytortractor import PyCorrTorch

    torch.set_num_threads(threads)
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as directory:
        toy = quiet(ToyData, directory, nev=nev).load()
        path, operators = quiet(_setup, case, directory, wick_3pi, rng)
        baseline = peak_memory_mb()

        def evaluate(t_sink, t_source):
            correlator = PyCorrTorch(SinkTime=t_sink, SourceTime=t_source, Hadrons=operators, Path_Wicktract=path,
                                     engine=engine)
            return correlator.TorchTractor(All_Perambulators=toy.loaded_perambs, ModeDoublets=toy.loaded_doublets,
                                           ModeTriplets=toy.loaded_triplets)

        start = time.perf_counter()
        quiet(evaluate, 2, 0)
        first = time.perf_counter() - start
        start = time.perf_counter()
        value = quiet(evaluate, 3, 1)
        second = time.perf_counter() - start
        print(json.dumps({"case": case, "engine": engine, "nev": nev, "first": first, "time": second,
                          "memory": peak_memory_mb() - baseline, "value": [value.real, value.imag]}))


# ------------------------------------------------------------------------------ driver
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", default=",".join(CASES), help=f"comma-separated subset of {list(CASES)}")
    parser.add_argument("--engines", default="stacked,factorized", help="comma-separated: stacked, factorized")
    parser.add_argument("--nev", type=int, default=None, help="number of eigenvectors (default: per correlator)")
    parser.add_argument("--threads", type=int, default=2, help="torch CPU threads (default 2)")
    parser.add_argument("--wick-3pi", default=None, help="Wick-diagram file for the three-pion correlators")
    parser.add_argument("--slow", action="store_true", help="also run the stacked engine on 3pi-terms")
    parser.add_argument("--worker", nargs=3, metavar=("CASE", "ENGINE", "NEV"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        case, engine, nev = args.worker
        worker(case, engine, int(nev), args.threads, args.wick_3pi)
        return

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    for case in cases:
        if case not in CASES:
            parser.error(f"unknown correlator {case!r}; choose from {list(CASES)}")
    print(f"{'correlator':<38} {'N_ev':>4}  {'engine':<10} {'time/pair':>10} {'memory':>9}  value")
    for case in cases:
        description, default_nev = CASES[case]
        nev = args.nev or default_nev
        results = {}
        for engine in engines:
            if case == "3pi-terms" and engine == "stacked" and not args.slow:
                print(f"{description:<38} {nev:>4}  {engine:<10} {'skipped (--slow)':>21}")
                continue
            command = [sys.executable, os.path.abspath(__file__), "--worker", case, engine, str(nev),
                       "--threads", str(args.threads)]
            if args.wick_3pi:
                command += ["--wick-3pi", os.path.abspath(args.wick_3pi)]
            run = subprocess.run(command, capture_output=True, text=True)
            lines = [line for line in run.stdout.splitlines() if line.startswith("{")]
            if run.returncode != 0 or not lines:
                print(f"{description:<38} {nev:>4}  {engine:<10} failed:\n{run.stderr[-2000:]}")
                continue
            result = json.loads(lines[-1])
            results[engine] = complex(*result["value"])
            print(f"{description:<38} {nev:>4}  {engine:<10} {result['time']:>9.3f}s {result['memory']:>7.0f}MB  "
                  f"{results[engine]:.6e}")
        if len(results) == 2:
            a, b = results.values()
            print(f"{'':<38} {'':>4}  relative difference of the engines: {abs(a - b) / abs(b):.1e}")


if __name__ == "__main__":
    main()
