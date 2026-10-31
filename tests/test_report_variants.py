"""Reports for any set of variants (R5) and for units other than "inference"."""

import csv
import io
import json
from types import SimpleNamespace

from energy_footprint.adapters.callable import CallableVariant
from energy_footprint.core import (
    EvaluationOutput,
    MeasurementResult,
    ResolvedIntensity,
    TrackerSettings,
    VariantOutput,
    interpret,
    measure_variants,
    report_json,
    summary_csv,
)
from energy_footprint.core.carbon import IntensitySource

SETTINGS = TrackerSettings(country_iso_code="LUX")
INTENSITY = ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE)
CLI_LIKE_CONFIG = SimpleNamespace(warmup_runs=1, repetitions=3, min_duration_seconds=0.1, contention_threshold_pct=10)


def _three_batch_sizes(unit: str = "inference") -> EvaluationOutput:
    variants = [
        CallableVariant(f"batch={size}", sum, list(range(200)), batch_size=size, unit=unit) for size in (1, 50, 0)
    ]
    outputs = measure_variants(variants, SETTINGS, warmup_runs=1, repetitions=3, min_duration_s=0.1)
    return EvaluationOutput(INTENSITY, outputs, CLI_LIKE_CONFIG, SETTINGS)


def test_three_variants_are_all_reported():
    output = _three_batch_sizes()
    report = interpret(output, charts=False)

    assert "## How the variants compare" in report
    assert "Compared with **batch=1**" in report
    assert "- **batch=50**" in report and "- **batch=0**" in report
    assert "**Lowest energy" in report
    assert "## Should you use INT8?" not in report
    assert "## Reading the charts" not in report
    assert sum(line.startswith("| batch=") for line in report.splitlines()) == 3

    rows = list(csv.DictReader(io.StringIO(summary_csv(output).decode())))
    assert [r["variant"] for r in rows] == ["batch=1", "batch=50", "batch=0"]
    data = json.loads(report_json(output))
    assert len(data["variants"]) == 3
    assert "unit" not in data  # "inference" keeps the AISC keys


def test_other_units_are_named_in_the_report_and_json():
    output = _three_batch_sizes(unit="search")
    report = interpret(output, charts=False)

    assert "per search" in report
    assert "searches" in report  # scaled table and throughput header
    assert "per inference" not in report
    data = json.loads(report_json(output))
    assert data["unit"] == "search"
    # CSV keys stay the same whatever the unit
    header = next(csv.reader(io.StringIO(summary_csv(output).decode())))
    assert "energy_uj_per_inference" in header and "inferences" in header


def test_settings_lists_only_what_the_run_has():
    report = interpret(_three_batch_sizes(), charts=False)
    settings = report[report.index("## Settings used") :]

    assert "Warm-up passes" in settings and "Contention threshold" in settings
    assert "Compare with INT8" not in settings
    assert "Target column" not in settings


def _result(variant: str, energy_kwh: float, background: float) -> MeasurementResult:
    return MeasurementResult(
        variant,
        10,
        100,
        1.0,
        energy_kwh,
        energy_kwh,
        0.0,
        0.0,
        1e-6,
        50.0,
        "estimated-tdp",
        False,
        background,
        10.0,
        [0.001] * 10,
    )


def test_comparison_is_provisional_when_unreliable():
    output = EvaluationOutput(
        INTENSITY,
        [VariantOutput(_result("model-a", 2e-6, 3)), VariantOutput(_result("model-b", 1e-6, 40))],
    )
    report = interpret(output)

    assert "**model-b** uses **50% less energy**" in report
    assert "**Lowest energy (provisional, results not reliable): model-b**" in report
