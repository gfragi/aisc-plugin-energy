"""contract.py's copies match the energy-footprint version this plugin pins, and nothing imports it early.

The AISC backend lists the plugins without installing energy-footprint, so the plugins keep copies of the few
values that listing needs (see aisc_plugin_energy/contract.py). When energy-footprint changes one of them,
these tests fail: update the copy, and say so if it changes the AISC contract.
"""

import ast
from pathlib import Path

import pytest

from aisc_plugin_energy import InferenceEnergyPlugin, LlmEnergyPlugin, contract

PACKAGE = Path(contract.__file__).parent


def test_onnx_metric_names_match_the_core():
    from energy_footprint.core.measures import METRICS

    assert contract.ONNX_METRIC_NAMES == tuple(METRICS)
    assert InferenceEnergyPlugin().get_metrics() == list(METRICS)


def test_llm_metric_names_match_the_core():
    from energy_footprint.core.measures import per_unit_metric_names

    names = per_unit_metric_names("token", measured=True)
    names += [n for n in per_unit_metric_names("request", measured=True) if n not in names]
    assert contract.LLM_METRIC_NAMES == tuple(names)
    assert LlmEnergyPlugin().get_metrics() == names


def test_task_types_match_the_core():
    from energy_footprint.core.quality import TaskType

    assert [t.value for t in contract.TaskType] == [t.value for t in TaskType]


def test_default_template_matches_the_core():
    from energy_footprint.adapters.openai_chat import DEFAULT_TEMPLATE

    assert contract.DEFAULT_TEMPLATE == DEFAULT_TEMPLATE


@pytest.mark.parametrize("zone", ["GR", "de", "US-CAL-CISO", "IT-NO", " LU ", "", None, "G", "GR_1", "A-B-C-D-E"])
def test_zone_check_matches_the_core(zone):
    from energy_footprint.core import carbon

    assert contract.ZONE_PATTERN.pattern == carbon.ZONE_PATTERN.pattern
    assert contract.valid_zone(zone) == carbon.valid_zone(zone)


def _module_level_imports(tree: ast.Module) -> set[str]:
    """Modules imported outside functions (TYPE_CHECKING blocks excluded)."""
    found: set[str] = set()

    def visit(nodes):
        for node in nodes:
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module)
            elif isinstance(node, ast.If):
                if not (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"):
                    visit(node.body)
                visit(node.orelse)
            elif isinstance(node, ast.Try):
                visit(node.body + node.orelse + node.finalbody)
                for handler in node.handlers:
                    visit(handler.body)
            elif isinstance(node, (ast.ClassDef, ast.With)):
                visit(node.body)

    visit(tree.body)
    return found


@pytest.mark.parametrize("path", sorted(PACKAGE.glob("*.py")), ids=lambda p: p.name)
def test_no_module_level_import_of_the_core_or_heavy_libraries(path):
    heavy = {"energy_footprint", "numpy", "pandas", "onnxruntime", "onnx", "codecarbon", "sklearn", "requests"}
    imported = {name.split(".")[0] for name in _module_level_imports(ast.parse(path.read_text()))}
    assert not imported & heavy, f"{path.name} imports {imported & heavy} at module level"


def test_the_import_check_catches_a_core_import():
    tree = ast.parse("from energy_footprint.core.measures import METRICS\n")
    assert "energy_footprint.core.measures" in _module_level_imports(tree)
    tree = ast.parse("if TYPE_CHECKING:\n    from energy_footprint.core.result import EvaluationOutput\n")
    assert not _module_level_imports(tree)
