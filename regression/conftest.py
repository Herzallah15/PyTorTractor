"""Fixtures of the regression tests on production data (run with ``pytest regression``).

Input files are read from one folder, ``regression/data`` by default (override with the
environment variable ``PYTORTRACTOR_REGRESSION_DATA``).  A test whose files are missing
is skipped, and the skip message names the files.

``Hadrons_from_Strings`` looks for operator files at ``../Hadron_Info/<name>.h5``,
relative to the working directory.  Each test therefore runs from a temporary folder
whose parent contains ``Hadron_Info/`` with links to the operator files in the data
folder; the package itself is used unchanged.

Options: ``--engine=stacked`` runs the tests with the stacked contraction engine instead
of the default one; ``--tolerance-report`` lists the comparisons that come closest to
their tolerance.
"""

import os
import sys

import pytest

from regression_support import DATA_DIR, DEVICE, OPERATOR_FILES, REPO_ROOT, data_path, quiet, require

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def pytest_addoption(parser):
    try:
        parser.addoption("--engine", choices=("factorized", "stacked"), default=None,
                         help="contraction engine of PyCorrTorch (default: the package default, 'factorized')")
    except ValueError:
        # already added by test/conftest.py: pytest was started in the repository root
        pass
    parser.addoption("--tolerance-report", action="store_true", default=False,
                     help="list the comparisons that use the largest fraction of their tolerance")


def pytest_configure(config):
    engine = config.getoption("--engine", default=None)
    if engine is not None:
        import pytortractor

        pytortractor.set_default_engine(engine)


def pytest_report_header(config):
    import pytortractor

    return (f"pytortractor {pytortractor.__version__}, default contraction engine: "
            f"{pytortractor.get_default_engine()}, data: {DATA_DIR}, device: {DEVICE}")


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not config.getoption("--tolerance-report", default=False):
        return
    from regression_support import TOLERANCE_USAGE

    terminalreporter.section("tolerance used (|difference| / allowed difference, largest first)")
    for usage, name in sorted(TOLERANCE_USAGE, reverse=True)[:15]:
        terminalreporter.write_line(f"{100 * usage:7.1f} %  {name}")


@pytest.fixture(scope="session")
def work_dir(tmp_path_factory):
    """``<tmp>/run``, with ``<tmp>/Hadron_Info/`` linking to the operator files."""
    base = tmp_path_factory.mktemp("regression")
    (base / "Hadron_Info").mkdir()
    for name in OPERATOR_FILES:
        if os.path.isfile(data_path(name)):
            os.symlink(data_path(name), base / "Hadron_Info" / name)
    (base / "run").mkdir()
    return base / "run"


@pytest.fixture(autouse=True)
def run_in_work_dir(work_dir, monkeypatch):
    """Every test runs from ``work_dir`` and starts with empty caches."""
    import pytortractor

    monkeypatch.chdir(work_dir)
    pytortractor.clear_caches()
    yield
    pytortractor.clear_caches()


@pytest.fixture(scope="session")
def device():
    import torch

    return torch.device(DEVICE)


@pytest.fixture(scope="session")
def config1(device):
    """Configuration 1 (4 eigenvectors): perambulators, sparse grids and mode doublets."""
    require("perambs_ud_1.hdf5", "perambs_s_1.hdf5", "sparse_perambs_ud.hdf5",
            "sparse_perambs_s.hdf5", "mode_doublets_1.hdf5")
    from pytortractor import PyTor_MDoublet, PyTor_Perambulator, PyTor_SG_Perambulator

    def peram(name):
        return quiet(PyTor_Perambulator, Path_Perambulator=data_path(name), Device=device,
                     Double_Reading=False, cplx128=True)

    def sparse(name):
        return quiet(PyTor_SG_Perambulator, Path_Sparse_Grid=data_path(name),
                     LatticeExtent=(16, 16, 16), Device=device, Double_Reading=False, cplx128=True)

    return {
        "perambulators": {"Light": peram("perambs_ud_1.hdf5"), "Strange": peram("perambs_s_1.hdf5"),
                          "Charm": None},
        "sparse": {"Light": sparse("sparse_perambs_ud.hdf5"), "Strange": sparse("sparse_perambs_s.hdf5"),
                   "Charm": None},
        "doublets": quiet(PyTor_MDoublet, Path_ModeDoublet=data_path("mode_doublets_1.hdf5"),
                          Device=device, cplx128=True),
    }


@pytest.fixture(scope="session")
def triplets_compressed(device):
    """Mode triplets of configuration 1 from the compressed file (4 eigenvectors)."""
    require("mode_triplets_1_compact.hdf5")
    from pytortractor import PyTor_MTriplet

    return quiet(PyTor_MTriplet, Path_ModeTriplet=data_path("mode_triplets_1_compact.hdf5"),
                 Compressed=True, nEv=4, Device=device, cplx128=True)


@pytest.fixture(scope="session")
def triplets_full(device):
    """Mode triplets of configuration 1 from the full file, with the displaced triplets
    on quarks 2 and 3 constructed from those on quark 1 (``Use_Triplet_Identity``)."""
    require("mode_triplets_1_N.hdf5")
    from pytortractor import PyTor_MTriplet

    return quiet(PyTor_MTriplet, Path_ModeTriplet=data_path("mode_triplets_1_N.hdf5"),
                 Device=device, cplx128=True, Use_Triplet_Identity=True)


@pytest.fixture(scope="session")
def doublets_config5(device):
    """Mode doublets of configuration 5 (48 eigenvectors, data of Miguel's checks)."""
    require("mode_doublets_5.hdf5")
    from pytortractor import PyTor_MDoublet

    return quiet(PyTor_MDoublet, Path_ModeDoublet=data_path("mode_doublets_5.hdf5"),
                 Device=device, cplx128=True)
