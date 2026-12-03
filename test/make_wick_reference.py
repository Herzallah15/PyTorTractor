"""Reference Wick contractions for regression tests of the Wick-contraction code.

A catalogue of correlators (one to three hadrons at sink and source, transitions,
three-point functions and two-current insertions) is contracted with the installed
package.  The diagrams of every correlator are stored in the package's own file format
(``writeresults``), together with a manifest that records the operators, the number of
diagrams and the time the contraction took.

Commands::

    python make_wick_reference.py list                 # the catalogue
    python make_wick_reference.py check                # build all operators, check flavor conservation
    python make_wick_reference.py generate             # contract and store everything
    python make_wick_reference.py compare              # contract again and compare with the stored diagrams
    python make_wick_reference.py compare --against D  # compare two stored sets without contracting

Every correlator is contracted in its own process, so that a time limit can be imposed
and a crash does not stop the others.  ``generate`` skips correlators that are already
stored (use ``--force`` to redo them) and updates the manifest after every correlator,
so an interrupted run can simply be started again.

Two sets of diagrams agree if, after adding up the factors of diagrams with the same
topology, they contain the same topologies with the same factors.
"""

import argparse
import contextlib
import fnmatch
import io
import itertools
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_DIRECTORY = HERE / "wick_reference"
MANIFEST = "manifest.json"
DIAGRAMS = "diagrams"
FORMAT = 1

STATE_NAMES = (
    "Delta", "Sigma", "Nucleon", "Xi", "Lambda", "Omega", "Kaon", "KaonC", "Pion",
    "sigma", "Phi", "DMeson", "DMesonC", "Eta", "twoHO",
)


# ------------------------------------------------------------------------------ catalogue
CASES = []


def _hadrons(spec):
    return [spec] if isinstance(spec, str) else list(spec)


def case(name, *slices, tier=1):
    """``slices``: ``(time slice, barred, hadrons)`` in the order of the product."""
    if any(c["name"] == name for c in CASES):
        raise ValueError(f"duplicate correlator name {name!r}")
    CASES.append({
        "name": name,
        "tier": tier,
        "slices": [{"t": t, "bar": barred, "hadrons": _hadrons(h)} for t, barred, h in slices],
    })


def two_point(name, sink, source=None, tier=1):
    case(name, (1, False, sink), (0, True, sink if source is None else source), tier=tier)


def three_point(name, sink, current, source, tier=1):
    case(name, (1, False, sink), (2, False, current), (0, True, source), tier=tier)


def pair(rep, I, I3, A, B):
    return f"twoHO(rep={rep}, I={I}, I3={I3}, A={A}, B={B})"


p, n = "Nucleon(1/2)", "Nucleon(-1/2)"
pip, pi0, pim = "Pion(1)", "Pion(0)", "Pion(-1)"
Kp, K0 = "Kaon(1/2)", "Kaon(-1/2)"
K0bar, Km = "KaonC(1/2)", "KaonC(-1/2)"
eta, phi, sig = "Eta()", "Phi()", "sigma(0)"
Dup, Ddown = "DMeson(1/2)", "DMeson(-1/2)"
Dcup, Dcdown = "DMesonC(1/2)", "DMesonC(-1/2)"
Lam, Omg = "Lambda()", "Omega()"
Dlpp, Dlp, Dl0, Dlm = "Delta(3/2)", "Delta(1/2)", "Delta(-1/2)", "Delta(-3/2)"
Sgp, Sg0, Sgm = "Sigma(1)", "Sigma(0)", "Sigma(-1)"
Xi0, Xim = "Xi(1/2)", "Xi(-1/2)"

pipi_I0 = pair("(1, 1)", 0, 0, "Pion", "Pion")
pipi_I1 = pair("(1, 1)", 1, 1, "Pion", "Pion")
pipi_I1_0 = pair("(1, 1)", 1, 0, "Pion", "Pion")
pipi_I2_0 = pair("(1, 1)", 2, 0, "Pion", "Pion")
pipi_I2_1 = pair("(1, 1)", 2, 1, "Pion", "Pion")
NN_I0 = pair("(1/2, 1/2)", 0, 0, "Nucleon", "Nucleon")
NN_I1_0 = pair("(1/2, 1/2)", 1, 0, "Nucleon", "Nucleon")
KKbar_I0 = pair("(1/2, 1/2)", 0, 0, "Kaon", "KaonC")
KKbar_I1_0 = pair("(1/2, 1/2)", 1, 0, "Kaon", "KaonC")
KK_I1_0 = pair("(1/2, 1/2)", 1, 0, "Kaon", "Kaon")
NK_I0 = pair("(1/2, 1/2)", 0, 0, "Nucleon", "Kaon")
NK_I1_0 = pair("(1/2, 1/2)", 1, 0, "Nucleon", "Kaon")
NKbar_I0 = pair("(1/2, 1/2)", 0, 0, "Nucleon", "KaonC")
KbarN_I0 = pair("(1/2, 1/2)", 0, 0, "KaonC", "Nucleon")
NXi_I0 = pair("(1/2, 1/2)", 0, 0, "Nucleon", "Xi")
DDc_I0 = pair("(1/2, 1/2)", 0, 0, "DMeson", "DMesonC")
Npi_I1h = pair("(1/2, 1)", "1/2", "1/2", "Nucleon", "Pion")
Npi_I3h = pair("(1/2, 1)", "3/2", "1/2", "Nucleon", "Pion")
Kpi_I1h = pair("(1/2, 1)", "1/2", "1/2", "Kaon", "Pion")
Kpi_I3h = pair("(1/2, 1)", "3/2", "1/2", "Kaon", "Pion")
Kpi_I3h_3h = pair("(1/2, 1)", "3/2", "3/2", "Kaon", "Pion")
Xipi_I1h = pair("(1/2, 1)", "1/2", "1/2", "Xi", "Pion")
NSigma_I1h = pair("(1/2, 1)", "1/2", "1/2", "Nucleon", "Sigma")
Sigmapi_I0 = pair("(1, 1)", 0, 0, "Sigma", "Pion")
Sigmapi_I1_0 = pair("(1, 1)", 1, 0, "Sigma", "Pion")
NDelta_I1_0 = pair("(1/2, 3/2)", 1, 0, "Nucleon", "Delta")
piDelta_I1h = pair("(1, 3/2)", "1/2", "1/2", "Pion", "Delta")
Deltapi_I3h_3h = pair("(3/2, 1)", "3/2", "3/2", "Delta", "Pion")

# one hadron
for label, op in [
    ("pi+", pip), ("pi0", pi0), ("pi-", pim),
    ("K+", Kp), ("K0", K0), ("Kbar0", K0bar), ("K-", Km),
    ("eta", eta), ("phi", phi), ("sigma", sig),
    ("D_up", Dup), ("D_down", Ddown), ("Dc_up", Dcup), ("Dc_down", Dcdown),
    ("p", p), ("n", n),
    ("Delta++", Dlpp), ("Delta+", Dlp), ("Delta0", Dl0), ("Delta-", Dlm),
    ("Sigma+", Sgp), ("Sigma0", Sg0), ("Sigma-", Sgm),
    ("Xi0", Xi0), ("Xi-", Xim), ("Lambda", Lam), ("Omega", Omg),
]:
    two_point(f"1h_{label}", op)

two_point("1h_eta__sigma", eta, sig)
two_point("1h_phi__eta", phi, eta)
two_point("1h_sigma__phi", sig, phi)
two_point("1h_Sigma0__Lambda", Sg0, Lam)
two_point("1h_Lambda__Sigma0", Lam, Sg0)
two_point("1h_Delta+__p", Dlp, p)

# two hadrons, products of single hadrons
for label, ops, tier in [
    ("pi+pi+", [pip, pip], 1),
    ("pi+pi0", [pip, pi0], 1),
    ("pi0pi0", [pi0, pi0], 1),
    ("pi+pi-", [pip, pim], 1),
    ("K+K+", [Kp, Kp], 1),
    ("K+K0", [Kp, K0], 1),
    ("K+K-", [Kp, Km], 1),
    ("pi+K+", [pip, Kp], 1),
    ("K+pi+", [Kp, pip], 1),
    ("pi+Kbar0", [pip, K0bar], 1),
    ("eta_pi+", [eta, pip], 1),
    ("phi_pi+", [phi, pip], 1),
    ("phi_phi", [phi, phi], 1),
    ("eta_eta", [eta, eta], 1),
    ("D_Dc", [Dup, Dcup], 1),
    ("D_pi+", [Dup, pip], 1),
    ("p_pi+", [p, pip], 1),
    ("pi+_p", [pip, p], 1),
    ("n_pi0", [n, pi0], 1),
    ("p_K+", [p, Kp], 1),
    ("p_K-", [p, Km], 1),
    ("p_eta", [p, eta], 1),
    ("p_phi", [p, phi], 1),
    ("Lambda_pi+", [Lam, pip], 1),
    ("Sigma+_pi+", [Sgp, pip], 1),
    ("Xi0_pi+", [Xi0, pip], 1),
    ("Delta++_pi+", [Dlpp, pip], 1),
    ("Lambda_K+", [Lam, Kp], 1),
    ("Omega_pi+", [Omg, pip], 1),
    ("pp", [p, p], 1),
    ("pn", [p, n], 1),
    ("nn", [n, n], 1),
    ("Lambda_p", [Lam, p], 1),
    ("Sigma+_p", [Sgp, p], 1),
    ("Xi0_p", [Xi0, p], 1),
    ("Omega_p", [Omg, p], 1),
    ("Lambda_Lambda", [Lam, Lam], 1),
    ("Xi0_Xi0", [Xi0, Xi0], 1),
    ("Sigma+_Sigma+", [Sgp, Sgp], 1),
    ("Delta++_p", [Dlpp, p], 2),
    ("Delta++_Delta++", [Dlpp, Dlpp], 3),
    ("Omega_Omega", [Omg, Omg], 3),
]:
    two_point(f"2h_{label}", ops, tier=tier)

# two hadrons of definite isospin
for label, op, tier in [
    ("pipi_I0", pipi_I0, 1),
    ("pipi_I1", pipi_I1, 1),
    ("pipi_I1_I3_0", pipi_I1_0, 1),
    ("pipi_I2_I3_0", pipi_I2_0, 1),
    ("pipi_I2_I3_1", pipi_I2_1, 1),
    ("NN_I0", NN_I0, 1),
    ("NN_I1_I3_0", NN_I1_0, 1),
    ("KKbar_I0", KKbar_I0, 1),
    ("KKbar_I1_I3_0", KKbar_I1_0, 1),
    ("KK_I1_I3_0", KK_I1_0, 1),
    ("NK_I0", NK_I0, 1),
    ("NK_I1_I3_0", NK_I1_0, 1),
    ("NKbar_I0", NKbar_I0, 1),
    ("KbarN_I0", KbarN_I0, 1),
    ("NXi_I0", NXi_I0, 1),
    ("DDc_I0", DDc_I0, 1),
    ("Npi_I1half", Npi_I1h, 1),
    ("Npi_I3half", Npi_I3h, 1),
    ("Kpi_I1half", Kpi_I1h, 1),
    ("Kpi_I3half", Kpi_I3h, 1),
    ("Kpi_I3half_I3_3half", Kpi_I3h_3h, 1),
    ("Xipi_I1half", Xipi_I1h, 1),
    ("NSigma_I1half", NSigma_I1h, 1),
    ("Sigmapi_I0", Sigmapi_I0, 1),
    ("Sigmapi_I1_I3_0", Sigmapi_I1_0, 1),
    ("NDelta_I1_I3_0", NDelta_I1_0, 2),
    ("piDelta_I1half", piDelta_I1h, 2),
    ("Deltapi_I3half_I3_3half", Deltapi_I3h_3h, 2),
]:
    two_point(f"2h_{label}", op, tier=tier)

# one hadron <-> two hadrons
two_point("1h2h_rho__pipi_I1", pip, pipi_I1)
two_point("1h2h_pipi_I1__rho", pipi_I1, pip)
two_point("1h2h_sigma__pipi_I0", sig, pipi_I0)
two_point("1h2h_phi__KKbar_I0", phi, KKbar_I0)
two_point("1h2h_KKbar_I0__phi", KKbar_I0, phi)
two_point("1h2h_eta__KKbar_I0", eta, KKbar_I0)
two_point("1h2h_Kstar__Kpi_I1half", Kp, Kpi_I1h)
two_point("1h2h_Delta+__Npi_I3half", Dlp, Npi_I3h)
two_point("1h2h_p__Npi_I1half", p, Npi_I1h)
two_point("1h2h_Npi_I1half__p", Npi_I1h, p)
two_point("1h2h_Lambda__Sigmapi_I0", Lam, Sigmapi_I0)
two_point("1h2h_Lambda__NKbar_I0", Lam, NKbar_I0)
two_point("1h2h_Sigma+__Lambda_pi+", Sgp, [Lam, pip])

# three hadrons
for label, ops, tier in [
    ("pi+pi+pi+", [pip, pip, pip], 1),
    ("pi+pi+pi0", [pip, pip, pi0], 1),
    ("pi+pi+pi-", [pip, pip, pim], 1),
    ("pi+pi0pi-", [pip, pi0, pim], 1),
    ("K+K+K+", [Kp, Kp, Kp], 1),
    ("pi+pi+K+", [pip, pip, Kp], 1),
    ("pi+K+Kbar0", [pip, Kp, K0bar], 1),
    ("eta_pi+pi+", [eta, pip, pip], 1),
    ("pipi_I0_pi+", [pipi_I0, pip], 1),
    ("p_pi+pi+", [p, pip, pip], 1),
    ("p_pi+pi-", [p, pip, pim], 1),
    ("p_pipi_I0", [p, pipi_I0], 1),
    ("p_K+pi+", [p, Kp, pip], 1),
    ("Delta++_pi+pi+", [Dlpp, pip, pip], 2),
    ("pp_pi+", [p, p, pip], 2),
    ("pp_pi-", [p, p, pim], 2),
    ("pn_pi+", [p, n, pip], 2),
    ("NN_I0_pi+", [NN_I0, pip], 2),
    ("Lambda_NN_I0", [Lam, NN_I0], 2),
    ("Lambda_Lambda_p", [Lam, Lam, p], 2),
    ("ppp", [p, p, p], 3),
    ("ppn", [p, p, n], 3),
    ("pnn", [p, n, n], 3),
    ("NN_I0_p", [NN_I0, p], 3),
]:
    two_point(f"3h_{label}", ops, tier=tier)

# fewer hadrons <-> three hadrons
two_point("1h3h_pi+__pi+pi+pi-", pip, [pip, pip, pim])
two_point("2h3h_Npi_I1half__p_pi+pi-", Npi_I1h, [p, pip, pim])
two_point("2h3h_pp__pn_pi+", [p, p], [p, n, pip], tier=2)

# three-point functions: sink, current, source
three_point("3pt_pi+_pi0_pi+", pip, pi0, pip)
three_point("3pt_pi+_sigma_pi+", pip, sig, pip)
three_point("3pt_K+_pi0_K+", Kp, pi0, Kp)
three_point("3pt_K+_sigma_K+", Kp, sig, Kp)
three_point("3pt_K+_phi_K+", Kp, phi, Kp)
three_point("3pt_D_pi0_D", Dup, pi0, Dup)
three_point("3pt_p_pi0_p", p, pi0, p)
three_point("3pt_p_sigma_p", p, sig, p)
three_point("3pt_p_eta_p", p, eta, p)
three_point("3pt_p_phi_p", p, phi, p)
three_point("3pt_n_pi0_n", n, pi0, n)
three_point("3pt_p_pi-_n", p, pim, n)
three_point("3pt_Lambda_sigma_Lambda", Lam, sig, Lam)
three_point("3pt_Sigma+_pi0_Sigma+", Sgp, pi0, Sgp)
three_point("3pt_Xi0_sigma_Xi0", Xi0, sig, Xi0)
three_point("3pt_Omega_phi_Omega", Omg, phi, Omg)
three_point("3pt_Delta++_pi0_Delta++", Dlpp, pi0, Dlpp)
three_point("3pt_Delta+_pi0_p", Dlp, pi0, p)
three_point("3pt_p_K-_Lambda", p, Km, Lam)
three_point("3pt_Sigma+_pi-_Lambda", Sgp, pim, Lam)
three_point("3pt_pi+pi+_pi0_pi+pi+", [pip, pip], pi0, [pip, pip])
three_point("3pt_pp_pi0_pp", [p, p], pi0, [p, p])
three_point("3pt_NN_I0_sigma_NN_I0", NN_I0, sig, NN_I0, tier=2)
three_point("3pt_Npi_I1half_pi0_p", Npi_I1h, pi0, p)

# current at time slice 2 and source only
case("J_pi+__pi+", (2, False, pip), (0, True, pip))
case("J_K+__K+", (2, False, Kp), (0, True, Kp))
case("J_K+__Kpi_I1half", (2, False, Kp), (0, True, Kpi_I1h))
case("J_sigma__pipi_I0", (2, False, sig), (0, True, pipi_I0))

# two currents
case("4pt_p_pi0_pi0_p", (1, False, p), (2, False, pi0), (3, False, pi0), (0, True, p))
case("4pt_pi+_pi0_sigma_pi+", (1, False, pip), (2, False, pi0), (3, False, sig), (0, True, pip))


# ------------------------------------------------------------------------------ operators
def _namespace():
    from pytortractor.wick import states

    namespace = {name: getattr(states, name) for name in STATE_NAMES}
    namespace["__builtins__"] = {}
    return namespace


def _terms(operator):
    from pytortractor.wick.hadrons import mh2, mh3, mhdrn

    if isinstance(operator, (mhdrn, mh2, mh3)):
        return operator.gAhdrn()
    return [operator]


def build_operator(hadrons, barred):
    """Product of the hadrons (expressions of ``pytortractor.wick.states``), barred if requested."""
    from pytortractor.wick.hadrons import bar, h2, h3, mh2, mh3

    namespace = _namespace()
    factors = [eval(expression, dict(namespace)) for expression in hadrons]
    if len(factors) == 1:
        operator = factors[0]
    else:
        terms = []
        for combination in itertools.product(*(_terms(f) for f in factors)):
            term = combination[0]
            for factor in combination[1:]:
                term = term * factor
            terms.append(term)
        if all(isinstance(t, h2) for t in terms):
            operator = terms[0] if len(terms) == 1 else mh2(len(terms), *terms)
        elif all(isinstance(t, h3) for t in terms):
            operator = terms[0] if len(terms) == 1 else mh3(len(terms), *terms)
        else:
            raise ValueError(f"only products of up to three hadrons are supported: {hadrons}")
    return bar(operator) if barred else operator


def build_slices(slices):
    from pytortractor.wick.contraction import OpTimeSlice

    return [OpTimeSlice(s["t"], build_operator(s["hadrons"], s["bar"])) for s in slices]


def flavor_balance(slices):
    """Net number of quarks minus antiquarks of every flavor (first term of every operator)."""
    from pytortractor.wick.hadrons import hdrn

    balance = defaultdict(int)
    for s in slices:
        term = _terms(build_operator(s["hadrons"], s["bar"]))[0]
        for hadron in ([term] if isinstance(term, hdrn) else term.gAhdrn()):
            for quark in hadron.gqrks():
                if quark.endswith("B"):
                    balance[quark[:-1]] -= 1
                else:
                    balance[quark] += 1
    return {flavor: count for flavor, count in balance.items() if count}


def describe(slices):
    parts = []
    for s in slices:
        product = " * ".join(s["hadrons"])
        parts.append(f"t={s['t']}: " + (f"bar({product})" if s["bar"] else product))
    return " | ".join(parts)


# ------------------------------------------------------------------------------ diagrams
def read_diagrams(path):
    """``[(factor, frozenset({(quark, antiquark, flavor code)}))]`` from a file of ``writeresults``."""
    import h5py

    diagrams = []
    with h5py.File(path, "r") as f:
        results = f["Results"]
        for i in range(int(results.attrs["number_of_diagrams"])):
            group = results[f"Diagram_{i}"]
            topology = frozenset(
                (tuple(int(x) for x in row[0]), tuple(int(x) for x in row[1]), int(row[2][0]))
                for row in group["Topology"][()]
            )
            diagrams.append((complex(group["Factor"][()]), topology))
    return diagrams


def summed(diagrams, tolerance=1e-12):
    """Factors of diagrams with the same topology added up; vanishing ones removed."""
    total = defaultdict(complex)
    for factor, topology in diagrams:
        total[topology] += factor
    return {topology: f for topology, f in total.items() if abs(f) > tolerance}


def compare_diagrams(reference, new, rtol=1e-9, atol=1e-12):
    reference, new = summed(reference), summed(new)
    missing = [t for t in reference if t not in new]
    extra = [t for t in new if t not in reference]
    different = [
        t for t in reference
        if t in new and abs(reference[t] - new[t]) > atol + rtol * abs(reference[t])
    ]
    return {"missing": len(missing), "extra": len(extra), "different": len(different),
            "same": not (missing or extra or different)}


# ------------------------------------------------------------------------------ workers
def _paths(directory, name):
    folder = Path(directory) / DIAGRAMS
    return folder / f"{name}.hdf5", folder / f"{name}.partial.hdf5", folder / f"{name}.json"


def _contract(case_, directory):
    """Contract one correlator and store its diagrams (runs in a separate process)."""
    final, partial, status_file = _paths(directory, case_["name"])
    status = {"name": case_["name"]}
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            from pytortractor.wick.io import writeresults

            operators = build_slices(case_["slices"])
            start = time.perf_counter()
            product = operators[0] * operators[1]
            for operator in operators[2:]:
                product = product * operator
            diagrams = product.Laudtracto()
            seconds = time.perf_counter() - start
            writeresults(diagrams, *operators, path=str(partial))
        os.replace(partial, final)
        status.update(status="ok", seconds=seconds, diagrams=len(diagrams),
                      topologies=len(summed(read_diagrams(final))))
    except Exception as error:
        status.update(status="error", error=repr(error), traceback=traceback.format_exc())
        with contextlib.suppress(FileNotFoundError):
            partial.unlink()
    status_file.write_text(json.dumps(status, indent=1))


def run(cases, directory, jobs=1, timeout=None, on_done=None):
    """Contract ``cases`` in separate processes, at most ``jobs`` at a time."""
    (Path(directory) / DIAGRAMS).mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    pending = list(cases)
    running = {}
    results = {}
    width = max((len(c["name"]) for c in cases), default=10)
    total = len(cases)

    def finish(name, status):
        results[name] = status
        done = len(results)
        if status["status"] == "ok":
            line = f"{status['diagrams']:>8} diagrams {status['seconds']:>11.2f} s"
        else:
            line = status["status"].upper() + (f"  {status.get('error', '')}" if status["status"] == "error" else "")
        print(f"[{done:>3}/{total}] {name:<{width}} {line}", flush=True)
        if on_done is not None:
            on_done(name, status)

    try:
        while pending or running:
            while pending and len(running) < jobs:
                c = pending.pop(0)
                for path in _paths(directory, c["name"])[1:]:
                    with contextlib.suppress(FileNotFoundError):
                        path.unlink()
                process = context.Process(target=_contract, args=(c, str(directory)))
                process.start()
                running[c["name"]] = (process, time.monotonic())
            time.sleep(0.1)
            for name, (process, started) in list(running.items()):
                final, partial, status_file = _paths(directory, name)
                if not process.is_alive():
                    process.join()
                    del running[name]
                    if status_file.exists():
                        status = json.loads(status_file.read_text())
                    else:
                        status = {"name": name, "status": "error",
                                  "error": f"process ended with exit code {process.exitcode}"}
                    finish(name, status)
                elif timeout and time.monotonic() - started > timeout:
                    process.terminate()
                    process.join()
                    del running[name]
                    with contextlib.suppress(FileNotFoundError):
                        partial.unlink()
                    finish(name, {"name": name, "status": "timeout", "seconds": timeout})
    except KeyboardInterrupt:
        for name, (process, _) in running.items():
            process.terminate()
            process.join()
            with contextlib.suppress(FileNotFoundError):
                _paths(directory, name)[1].unlink()
        print("\ninterrupted", flush=True)
        raise
    return results


# ------------------------------------------------------------------------------ manifest
def environment():
    import pytortractor

    info = {
        "pytortractor_version": pytortractor.__version__,
        "pytortractor_path": str(Path(pytortractor.__file__).resolve().parent),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    source = Path(pytortractor.__file__).resolve().parent.parent
    try:
        commit = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        changes = subprocess.run(["git", "-C", str(source), "status", "--porcelain", "--", "pytortractor"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        info["git_commit"] = commit
        info["uncommitted_changes_in_package"] = bool(changes)
    except (OSError, subprocess.CalledProcessError):
        info["git_commit"] = None
    return info


def load_manifest(directory):
    path = Path(directory) / MANIFEST
    if path.exists():
        return json.loads(path.read_text())
    return {"format": FORMAT, "cases": {}}


def save_manifest(directory, manifest):
    path = Path(directory) / MANIFEST
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(manifest, indent=1))
    os.replace(temporary, path)


# ------------------------------------------------------------------------------ commands
def select(cases, patterns, max_tier):
    chosen = [c for c in cases if c["tier"] <= max_tier]
    if patterns:
        chosen = [c for c in chosen if any(fnmatch.fnmatchcase(c["name"], p) for p in patterns)]
    return sorted(chosen, key=lambda c: c["tier"])


def command_list(args):
    cases = select(CASES, args.only, args.max_tier)
    width = max(len(c["name"]) for c in cases)
    for c in cases:
        print(f"{c['name']:<{width}}  tier {c['tier']}  {describe(c['slices'])}")
    tiers = defaultdict(int)
    for c in cases:
        tiers[c["tier"]] += 1
    print(f"\n{len(cases)} correlators (" + ", ".join(f"tier {t}: {k}" for t, k in sorted(tiers.items())) + ")")


def command_check(args):
    cases = select(CASES, args.only, args.max_tier)
    problems = 0
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        reports = []
        for c in cases:
            try:
                build_slices(c["slices"])
                balance = flavor_balance(c["slices"])
                reports.append((c["name"], f"flavor not conserved: {balance}" if balance else None))
            except Exception as error:
                reports.append((c["name"], f"cannot be built: {error!r}"))
    for name, problem in reports:
        if problem:
            problems += 1
            print(f"{name}: {problem}")
    print(f"{len(cases)} correlators checked, {problems} with problems")
    return 1 if problems else 0


def command_generate(args):
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(directory)
    manifest["format"] = FORMAT
    cases = select(CASES, args.only, args.max_tier)
    if not args.force:
        cases = [c for c in cases if manifest["cases"].get(c["name"], {}).get("status") != "ok"]
    if not cases:
        print("nothing to do")
        return 0
    env = environment()
    manifest.setdefault("created", datetime.now().isoformat(timespec="seconds"))
    by_name = {c["name"]: c for c in cases}
    print(f"pytortractor {env['pytortractor_version']} from {env['pytortractor_path']}")
    if env.get("uncommitted_changes_in_package"):
        print("warning: the package has uncommitted changes")
    print(f"{len(cases)} correlators, results in {directory}\n", flush=True)

    def on_done(name, status):
        entry = {
            "tier": by_name[name]["tier"],
            "description": describe(by_name[name]["slices"]),
            "slices": by_name[name]["slices"],
            "file": f"{DIAGRAMS}/{name}.hdf5" if status["status"] == "ok" else None,
            **{k: v for k, v in status.items() if k != "name"},
            "generated": datetime.now().isoformat(timespec="seconds"),
            "environment": env,
        }
        manifest["cases"][name] = entry
        manifest["updated"] = entry["generated"]
        save_manifest(directory, manifest)

    results = run(cases, directory, jobs=args.jobs, timeout=args.timeout, on_done=on_done)
    failed = [name for name, s in results.items() if s["status"] != "ok"]
    print(f"\n{len(results) - len(failed)} stored, {len(failed)} failed or timed out")
    for name in failed:
        print(f"  {name}: {results[name]['status']}")
    return 1 if failed else 0


def command_compare(args):
    reference_directory = Path(args.directory)
    reference = load_manifest(reference_directory)
    stored = [
        {"name": name, "tier": entry["tier"], "slices": entry["slices"]}
        for name, entry in reference["cases"].items() if entry.get("status") == "ok"
    ]
    cases = select(stored, args.only, args.max_tier)
    if not cases:
        print("no stored correlators selected")
        return 1

    with contextlib.ExitStack() as stack:
        if args.against:
            new_directory = Path(args.against)
            new = {name: entry for name, entry in load_manifest(new_directory)["cases"].items()}
        else:
            new_directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="wick_")))
            print(f"contracting {len(cases)} correlators again\n", flush=True)
            new = run(cases, new_directory, jobs=args.jobs, timeout=args.timeout)
            print()

        width = max(len(c["name"]) for c in cases)
        print(f"{'correlator':<{width}}  {'result':<10} {'reference s':>12} {'new s':>12} {'speed-up':>9}")
        bad = 0
        total_reference = total_new = 0.0
        for c in cases:
            name = c["name"]
            old = reference["cases"][name]
            status = new.get(name, {"status": "missing"})
            if status.get("status") != "ok":
                bad += 1
                print(f"{name:<{width}}  {status.get('status', 'missing').upper():<10}")
                continue
            result = compare_diagrams(
                read_diagrams(reference_directory / DIAGRAMS / f"{name}.hdf5"),
                read_diagrams(new_directory / DIAGRAMS / f"{name}.hdf5"),
                rtol=args.rtol, atol=args.atol,
            )
            if result["same"]:
                verdict = "same"
            else:
                bad += 1
                verdict = "DIFFERENT"
            speedup = old["seconds"] / status["seconds"] if status["seconds"] > 0 else float("inf")
            total_reference += old["seconds"]
            total_new += status["seconds"]
            line = f"{name:<{width}}  {verdict:<10} {old['seconds']:>12.2f} {status['seconds']:>12.2f} {speedup:>8.1f}x"
            if not result["same"]:
                line += (f"   missing {result['missing']}, extra {result['extra']},"
                         f" different factors {result['different']}")
            print(line)
        print(f"\n{len(cases) - bad} of {len(cases)} correlators agree with the reference")
        if total_new > 0:
            print(f"total contraction time: reference {total_reference:.1f} s, new {total_new:.1f} s "
                  f"({total_reference / total_new:.1f}x)")
    return 1 if bad else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, directory=True):
        p.add_argument("--only", nargs="+", metavar="PATTERN",
                       help="correlators whose names match one of these patterns (e.g. '3h_*' 'pp')")
        p.add_argument("--max-tier", type=int, default=3, choices=(1, 2, 3),
                       help="1: seconds, 2: up to minutes, 3: hours (default: all)")
        if directory:
            p.add_argument("--directory", default=str(DEFAULT_DIRECTORY),
                           help=f"reference directory (default: {DEFAULT_DIRECTORY})")

    def running(p):
        p.add_argument("--jobs", type=int, default=1, help="correlators contracted at the same time (default 1)")
        p.add_argument("--timeout", type=float, default=None, help="time limit per correlator in seconds")

    common(sub.add_parser("list", help="print the catalogue"), directory=False)
    common(sub.add_parser("check", help="build all operators and check flavor conservation"), directory=False)
    g = sub.add_parser("generate", help="contract and store the diagrams")
    common(g)
    running(g)
    g.add_argument("--force", action="store_true", help="contract again correlators that are already stored")
    c = sub.add_parser("compare", help="compare the installed code with the stored diagrams")
    common(c)
    running(c)
    c.add_argument("--against", metavar="DIRECTORY",
                   help="compare with diagrams stored there instead of contracting again")
    c.add_argument("--rtol", type=float, default=1e-9)
    c.add_argument("--atol", type=float, default=1e-12)

    args = parser.parse_args(argv)
    commands = {"list": command_list, "check": command_check,
                "generate": command_generate, "compare": command_compare}
    return commands[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())
