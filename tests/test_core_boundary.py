"""core/ is the measurement method alone: no ONNX or AISC imports, heavy libraries only inside functions.

adapters/ may use their model's libraries, but only inside functions, and never AISC.

Checked by parsing the source, so nothing in core/ has to be importable without its dependencies.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "energy_footprint"
CORE = PACKAGE / "core"
ADAPTERS = PACKAGE / "adapters"
# Not allowed anywhere in core/ (R1 in docs/sdlc/spec.md)
FORBIDDEN = {"onnxruntime", "onnx", "aisc_plugin_interface"}
# Allowed inside functions only: the AISC backend imports the package without these installed
HEAVY = {"numpy", "pandas", "codecarbon", "psutil", "requests", "sklearn", "pydantic"}
# Adapters: the model's libraries are allowed, inside functions; AISC belongs to the frontends
ADAPTER_FORBIDDEN = {"aisc_plugin_interface"}
ADAPTER_HEAVY = HEAVY | {"onnxruntime", "onnx"}


def _imported_roots(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module.split(".")[0]]
    return []


def _is_type_checking(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _module_level_imports(body: list[ast.stmt]) -> list[ast.stmt]:
    """Imports that run when the module is imported: top level, and inside top-level if/try blocks."""
    found = []
    for node in body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            found.append(node)
        elif isinstance(node, ast.If) and not _is_type_checking(node):
            found += _module_level_imports(node.body) + _module_level_imports(node.orelse)
        elif isinstance(node, ast.Try):
            found += _module_level_imports(node.body + node.orelse + node.finalbody)
            for handler in node.handlers:
                found += _module_level_imports(handler.body)
    return found


def violations(
    source: str,
    forbidden: set[str] = FORBIDDEN,
    heavy: set[str] = HEAVY,
    sibling_packages: frozenset[str] = frozenset(),
) -> list[str]:
    """Problems in one module's source; the defaults are core/'s rules.

    `sibling_packages`: packages next to this one that it may import relatively (adapters may use core).
    """
    tree = ast.parse(source)
    problems = []
    for node in ast.walk(tree):
        problems += [f"imports {root}" for root in _imported_roots(node) if root in forbidden]
        if isinstance(node, ast.ImportFrom) and node.level > 1:
            sibling = (node.module or "").split(".")[0]
            if not (node.level == 2 and sibling in sibling_packages):
                problems.append(f"relative import leaves its package: {'.' * node.level}{node.module or ''}")
    for node in _module_level_imports(tree.body):
        problems += [f"imports {root} at module level" for root in _imported_roots(node) if root in heavy]
    return problems


def adapter_violations(source: str) -> list[str]:
    return violations(source, ADAPTER_FORBIDDEN, ADAPTER_HEAVY, sibling_packages=frozenset({"core"}))


def core_files() -> list[Path]:
    return sorted(CORE.glob("*.py"))


def adapter_files() -> list[Path]:
    return sorted(ADAPTERS.glob("*.py"))


def test_core_has_files():
    assert {p.name for p in core_files()} >= {"carbon.py", "measure.py", "quality.py", "report.py", "result.py"}


@pytest.mark.parametrize("path", core_files(), ids=lambda p: p.name)
def test_core_file_respects_boundary(path):
    assert violations(path.read_text()) == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import onnxruntime", "imports onnxruntime"),
        ("def f():\n    from onnxruntime import InferenceSession", "imports onnxruntime"),
        ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import onnx", "imports onnx"),
        ("from aisc_plugin_interface import Measure", "imports aisc_plugin_interface"),
        ("import numpy as np", "imports numpy at module level"),
        ("try:\n    import codecarbon\nexcept ImportError:\n    pass", "imports codecarbon at module level"),
        ("from ..plugin import METRICS", "relative import leaves its package: ..plugin"),
        ("from ..core.measure import measure", "relative import leaves its package: ..core.measure"),
    ],
)
def test_boundary_check_catches(source, expected):
    assert expected in violations(source)


@pytest.mark.parametrize(
    "source",
    [
        "def f():\n    import numpy as np",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from codecarbon import OfflineEmissionsTracker",
        "from .result import MeasurementResult",
        "import statistics\nfrom dataclasses import dataclass",
    ],
)
def test_boundary_check_allows(source):
    assert violations(source) == []


def test_core_public_names_resolve():
    from energy_footprint import core

    assert all(getattr(core, name) is not None for name in core.__all__)
    assert {"measure", "Workload", "Variant", "MeasurementResult", "interpret"} <= set(core.__all__)


@pytest.mark.parametrize("path", adapter_files(), ids=lambda p: p.name)
def test_adapter_file_respects_boundary(path):
    assert adapter_violations(path.read_text()) == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from aisc_plugin_interface import BaseInputProvider", "imports aisc_plugin_interface"),
        ("import onnxruntime", "imports onnxruntime at module level"),
        ("import pandas as pd", "imports pandas at module level"),
        ("from ..frontends.aisc_plugin import METRICS", "relative import leaves its package: ..frontends.aisc_plugin"),
    ],
)
def test_adapter_check_catches(source, expected):
    assert expected in adapter_violations(source)


def test_adapter_check_allows_model_libraries_in_functions_and_core():
    assert adapter_violations("def f():\n    from onnxruntime import InferenceSession") == []
    assert adapter_violations("from ..core.measure import Workload") == []
