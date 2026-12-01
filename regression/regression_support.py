"""Helpers shared by the regression tests: input files, quiet calls, comparisons."""

import contextlib
import io
import os
import re

import numpy as np
import pytest

REGRESSION_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(REGRESSION_DIR)

# All input files (.h5 / .hdf5) of the regression tests live in one folder.
DATA_DIR = os.path.abspath(
    os.environ.get("PYTORTRACTOR_REGRESSION_DATA", os.path.join(REGRESSION_DIR, "data"))
)
# torch device for the loaded tensors, e.g. PYTORTRACTOR_REGRESSION_DEVICE=cuda
DEVICE = os.environ.get("PYTORTRACTOR_REGRESSION_DEVICE", "cpu")

OPERATOR_FILES = (
    "meson_operators.h5",
    "baryon_operators.h5",
    "meson_meson_operators.h5",
    "meson_baryon_operators.h5",
    "baryon_baryon_operators.h5",
)

# Every comparison allows, on top of version_1's tolerance, a rounding margin of a few
# units in the last place of the reference value: some version_1 tolerances lie below
# one unit in the last place (e.g. 1e-12 for a value of 39108.66...), so they can only
# be met by bit-identical floating-point arithmetic.
ROUNDING = 8 * np.finfo(float).eps

# Largest |difference| / allowed difference of every comparison, for --tolerance-report.
TOLERANCE_USAGE = []


def data_path(name):
    return os.path.join(DATA_DIR, name)


def require(*names):
    """Skip the calling test unless all ``names`` exist in the data folder."""
    missing = [name for name in names if not os.path.isfile(data_path(name))]
    if missing:
        pytest.skip(f"input file(s) missing in {DATA_DIR}: {', '.join(missing)}")


def quiet(function, *args, **kwargs):
    """Call ``function`` without its console output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def operator_files(correlator_string):
    """Operator-information files that ``Hadrons_from_Strings`` reads for a correlator."""
    from pytortractor.operators.strings import is_meson

    files = []
    for name in re.findall(r"\{(?:J )?([A-Za-z_]+)", correlator_string):
        parts = name.split("_")
        constituents = parts[1:] if (len(parts) == 3 and parts[0].startswith("iso")) else [name]
        kinds = ["meson" if is_meson(c) else "baryon" for c in constituents]
        files += [f"{kind}_operators.h5" for kind in kinds]
        if len(kinds) == 2:
            files.append(f"{kinds[0]}_{kinds[1]}_operators.h5")
    return sorted(set(files))


def assert_matches(name, values, reference, tolerance, times=None):
    """Compare real and imaginary parts like version_1's ``compare_c_results``.

    ``|value - reference|`` must not exceed ``tolerance`` plus the rounding margin, for
    the real and for the imaginary part of every value.  All differing values are
    reported together, labelled by their time slice (``times``, default 0, 1, 2, ...).
    """
    assert len(values) == len(reference), f"{name}: {len(values)} values, {len(reference)} references"
    times = range(len(values)) if times is None else times
    failures = []
    usage = 0.0
    for t, value, ref in zip(times, values, reference):
        value, ref = complex(value), complex(ref)
        allowed = tolerance + ROUNDING * abs(ref)
        diff = value - ref
        usage = max(usage, abs(diff.real) / allowed, abs(diff.imag) / allowed)
        if abs(diff.real) > allowed or abs(diff.imag) > allowed:
            failures.append(f"  t={t}: got {value!r}, expected {ref!r}, difference {diff!r}")
    TOLERANCE_USAGE.append((usage, name))
    if failures:
        pytest.fail(
            f"{name}: {len(failures)} of {len(values)} values differ "
            f"(tolerance {tolerance:g} plus rounding margin)\n" + "\n".join(failures),
            pytrace=False,
        )
