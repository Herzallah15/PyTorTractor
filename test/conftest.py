import os
import sys
import zlib

import matplotlib

matplotlib.use("Agg")

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TEST_DIR)
for path in (TEST_DIR, REPO_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from toy import ToyData, write_wick_file  # noqa: E402


def pytest_addoption(parser):
    try:
        parser.addoption("--engine", choices=("factorized", "stacked"), default=None,
                         help="contraction engine of PyCorrTorch for all tests that do not choose one themselves "
                              "(default: the package default, 'factorized')")
    except ValueError:
        # already added by regression/conftest.py: pytest was started in the repository root
        pass


def pytest_configure(config):
    engine = config.getoption("--engine", default=None)
    if engine is not None:
        import pytortractor

        pytortractor.set_default_engine(engine)


def pytest_report_header(config):
    import pytortractor

    return f"pytortractor {pytortractor.__version__}, default contraction engine: {pytortractor.get_default_engine()}"


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    """Toy perambulators, modes and sparse grids, written to disk and loaded."""
    return ToyData(str(tmp_path_factory.mktemp("toy"))).load()


@pytest.fixture(scope="session")
def wick(tmp_path_factory):
    """``wick(name, *slices)`` -> path of a Wick-diagram file, generated once per name."""
    directory = tmp_path_factory.mktemp("wick")
    cache = {}

    def make(name, *slices):
        if name not in cache:
            path = str(directory / f"{name}.h5")
            write_wick_file(path, *slices)
            cache[name] = path
        return cache[name]

    return make


@pytest.fixture(autouse=True)
def fresh_caches():
    """Every test starts with empty caches and caching enabled."""
    import pytortractor

    pytortractor.set_cache_enabled(True)
    pytortractor.clear_caches()
    yield
    pytortractor.set_cache_enabled(True)
    pytortractor.clear_caches()


@pytest.fixture
def rng(request):
    seed = zlib.crc32(request.node.nodeid.encode())
    return np.random.default_rng(seed)
