"""Scripts written for version_1 keep working through the modules in ``Source/``."""

import ast
import builtins
import os
import runpy
import sys

import pytest

import pytortractor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO, "Source")
VERSION_1 = os.path.join(REPO, "version_1", "Source")
MODULES = ["contractions_handler", "hadron_states", "TorClasses", "Hadrontractions_Converter", "Hadron_Info_Converter",
           "PyTorDefinitions", "PyTor_S_Definitions", "SubDiagraming_jit", "PyTorTractor_SingleHadron",
           "PyTorTractor", "Task", "WickDiagrams_Merger"]
REMOVED = {"HDF5_FILE", "MDT_Laph", "Perambulator_Laph", "Perambulator_Mode_Handler_PStacked", "Prmp_Set",
           "SpnFF_XTractor", "load_path_from_hdf5", "path_exists_in_hdf5", "save_path_to_hdf5",
           "TorchTractor_SingleCorWorking"}
USED_BY_SCRIPTS = ["PyCorrTorch", "PyTor_Perambulator", "PyTor_SG_Perambulator", "PyTor_MDoublet", "PyTor_MTriplet",
                   "Hadrons_from_Strings", "get_best_device", "Hadron", "TwoHadron", "ThreeHadron", "OpTimeSlice",
                   "bar", "Pion", "Kaon", "KaonC", "Eta", "Phi", "Nucleon", "Lambda", "twoHO", "writeresults",
                   "merge_hdf5_files", "cluster_extractor", "combine_all", "np", "torch", "h5py"]


def star_import(module):
    namespace = {}
    sys.path.insert(0, SOURCE)
    try:
        exec(f"from {module} import *", namespace)
    finally:
        sys.path.remove(SOURCE)
    return namespace


@pytest.mark.parametrize("module", MODULES)
def test_every_version_1_module_name_still_imports(module):
    namespace = star_import(module)
    missing = [name for name in USED_BY_SCRIPTS if name not in namespace]
    assert not missing
    assert namespace["PyCorrTorch"] is pytortractor.PyCorrTorch


def test_run_as_a_script_like_in_a_notebook():
    namespace = runpy.run_path(os.path.join(SOURCE, "PyTorTractor.py"))
    assert namespace["PyCorrTorch"] is pytortractor.PyCorrTorch
    assert "np" in namespace and "plt" in namespace


def top_level_names(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return {n for n in names if not n.startswith("_")}


@pytest.mark.skipif(not os.path.isdir(VERSION_1), reason="version_1/ not present")
def test_all_version_1_definitions_are_still_provided():
    from pytortractor import legacy

    defined = set()
    for module in MODULES:
        defined |= top_level_names(os.path.join(VERSION_1, f"{module}.py"))
    missing = sorted(defined - set(dir(legacy)) - REMOVED)
    assert not missing


def test_public_names_of_the_package():
    for name in pytortractor.__all__:
        assert hasattr(pytortractor, name), name
    assert pytortractor.__version__.startswith("2.")


def test_unit_test_scripts_only_use_provided_names():
    from pytortractor import legacy

    for script in ("UnitTests/Unit_Tests.py", "UnitTests/WD_Unit_Tests.py", "CT.py"):
        path = os.path.join(REPO, script)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path, encoding="utf-8").read())
        loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
        stored |= {a.asname or a.name.split(".")[0] for n in ast.walk(tree)
                   if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        stored |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        stored |= {a.arg for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda)) for a in n.args.args}
        free = loaded - stored - set(dir(builtins))
        free -= {"__file__"}
        if script == "CT.py":
            free -= {"device", "complex128"}  # not defined in CT.py itself
        assert free <= set(dir(legacy)), (script, sorted(free - set(dir(legacy))))
