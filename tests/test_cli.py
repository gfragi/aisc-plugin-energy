"""The standalone CLI end to end (R3): a scikit-learn model at three batch sizes, no ONNX, no AISC."""

import ast
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = "examples/sklearn_batch_sizes.py:variants"
FAST = [
    "--seconds", "0.3", "--repetitions", "1", "--warmup", "1", "--contention-threshold", "100", "--idle-baseline", "2",
    "--quiet",
]  # fmt: skip


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "energy_footprint.frontends.cli", *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_measures_a_non_onnx_model_and_writes_the_reports(tmp_path):
    result = run_cli("measure", EXAMPLE, *FAST, "--out", str(tmp_path))

    assert result.returncode == 0, result.stderr
    assert {p.name for p in tmp_path.iterdir()} == {
        "energy_summary.csv",
        "energy_report.json",
        "results_interpretation.md",
        "measures.json",
    }
    rows = list(csv.DictReader((tmp_path / "energy_summary.csv").open()))
    assert [r["variant"] for r in rows] == ["batch=1", "batch=64", "batch=all"]
    assert all(int(r["rows"]) == 500 and float(r["energy_uj_per_inference"]) > 0 for r in rows)
    assert len(json.loads((tmp_path / "energy_report.json").read_text())["variants"]) == 3
    report = (tmp_path / "results_interpretation.md").read_text()
    assert "## How the variants compare" in report
    assert "## Reading the charts" not in report
    assert "batch=all" in result.stdout  # the printed table


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("no_colon_here", "TARGET must look like"),
        ("missing_file.py:variants", "No such file"),
        ("examples/sklearn_batch_sizes.py:nope", "has no 'nope'"),
        ("energy_footprint.core:interpret", "error:"),
    ],
)
def test_bad_targets_fail_with_a_message(tmp_path, target, message):
    result = run_cli("measure", target, *FAST, "--out", str(tmp_path))

    assert result.returncode == 2
    assert message in result.stderr


def test_cli_does_not_import_aisc():
    tree = ast.parse((ROOT / "src" / "energy_footprint" / "frontends" / "cli.py").read_text())
    modules = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)} | {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    }
    assert not any("aisc" in m for m in modules)


def test_custom_metric_appears_by_name_everywhere(tmp_path):
    """R6: the example's custom metric "Error rate" is named in all four outputs; Accuracy is primary."""
    result = run_cli("measure", EXAMPLE, *FAST, "--out", str(tmp_path))
    assert result.returncode == 0, result.stderr

    measures = json.loads((tmp_path / "measures.json").read_text())
    error_rate = [m for m in measures if m["name"] == "Error rate"]
    assert len(error_rate) == 3 and all(m["direction"] == "lower" for m in error_rate)
    assert {m["dimensions"]["variant"] for m in error_rate} == {"batch=1", "batch=64", "batch=all"}
    assert all(
        {"name", "score", "unit", "direction", "description", "error", "dimensions", "time"} <= set(m) for m in measures
    )
    accuracy = [m for m in measures if m["name"] == "Accuracy"]
    assert len(accuracy) == 3 and not [m for m in measures if m["name"] == "Model Quality"]

    rows = list(csv.DictReader((tmp_path / "energy_summary.csv").open()))
    assert all(r["quality_metric"] == "Accuracy" and r["quality_2_metric"] == "Error rate" for r in rows)
    assert all(abs(float(r["quality_score"]) + float(r["quality_2_score"]) - 1) < 1e-9 for r in rows)

    report = json.loads((tmp_path / "energy_report.json").read_text())
    assert [q["metric"] for q in report["variants"][0]["qualities"]] == ["Accuracy", "Error rate"]

    interpretation = (tmp_path / "results_interpretation.md").read_text()
    assert "Error rate (lower is better)" in interpretation
    assert "Error rate (lower is better)" in result.stdout  # the printed table


def _target_file(tmp_path, body: str) -> str:
    path = tmp_path / "target.py"
    path.write_text(
        "from energy_footprint.adapters.callable import CallableVariant\n"
        "from energy_footprint.core import Comparison, MetricFunction\n\n"
        f"def variants():\n    return {body}\n"
    )
    return f"{path}:variants"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "Comparison([CallableVariant('a', sum, [1])], quality=[MetricFunction('Throughput', lambda w: 1.0)])",
            "has the name of a built-in measure",
        ),
        ("Comparison([CallableVariant('a', sum, [1])], quality=['accuracy'])", "is not a quality metric"),
        (
            "Comparison([CallableVariant('a', sum, [1])], quality=[MetricFunction('m', len), MetricFunction('m', len)])",
            "Quality metric names must be unique",
        ),
    ],
)
def test_bad_quality_metrics_fail_with_a_message(tmp_path, body, message):
    result = run_cli("measure", _target_file(tmp_path, body), *FAST, "--out", str(tmp_path / "out"))

    assert result.returncode == 2
    assert message in result.stderr
