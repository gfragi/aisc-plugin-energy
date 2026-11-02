"""core.measure_rows: the AISC form (one 'Model Quality') and the CLI form (each metric by its own name)."""

from energy_footprint.core import EvaluationOutput, MeasurementResult, QualityResult, ResolvedIntensity, VariantOutput
from energy_footprint.core.carbon import IntensitySource
from energy_footprint.core.measures import METRICS, measure_rows

INTENSITY = ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE)
ROW_KEYS = {"name", "score", "unit", "direction", "description", "error", "dimensions"}


def _m(variant: str) -> MeasurementResult:
    return MeasurementResult(
        variant, 10, 100, 1.0, 1e-6, 1e-6, 0.0, 0.0, 1e-6, 50.0, "estimated-tdp", False, 2.0, 10.0, [0.001] * 10
    )


def _output() -> EvaluationOutput:
    fnmr = QualityResult(None, "FNMR@FMR=1e-4", 0.01, higher_is_better=False, negligible=0.001)
    rank1 = QualityResult(None, "Rank-1", 0.97)
    return EvaluationOutput(
        INTENSITY,
        [
            VariantOutput(_m("fp32"), qualities=[fnmr, rank1]),
            VariantOutput(_m("int8"), qualities=[QualityResult(None, "FNMR@FMR=1e-4", 0.012, False, 0.001), rank1]),
        ],
    )


def by_name(rows, name, variant=None):
    return [r for r in rows if r["name"] == name and (variant is None or r["dimensions"].get("variant") == variant)]


def test_cli_form_names_each_metric_with_its_direction():
    rows = measure_rows(_output())

    assert all(set(r) == ROW_KEYS for r in rows)
    fnmr = by_name(rows, "FNMR@FMR=1e-4", "int8")[0]
    assert fnmr["score"] == 0.012 and fnmr["direction"] == "lower" and fnmr["unit"] is None
    assert by_name(rows, "Rank-1", "fp32")[0]["direction"] == "higher"
    assert not by_name(rows, "Model Quality")
    # The delta follows the primary metric, where lower is better
    delta = by_name(rows, "Quality Delta vs FP32", "int8")[0]
    assert delta["direction"] == "lower" and delta["description"] == "FNMR@FMR=1e-4"


def test_aisc_form_reports_only_the_primary_metric_as_model_quality():
    rows = measure_rows(_output(), quality_name="Model Quality")

    quality = by_name(rows, "Model Quality", "fp32")
    assert len(quality) == 1 and quality[0]["description"] == "FNMR@FMR=1e-4"
    assert not by_name(rows, "Rank-1")
    assert {r["name"] for r in rows} <= set(METRICS)
