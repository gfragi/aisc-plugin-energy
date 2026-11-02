"""Reports with custom and several quality metrics (R6): direction, tolerance and naming."""

import csv
import io
import json

from energy_footprint.core import (
    EvaluationOutput,
    MeasurementResult,
    QualityResult,
    ResolvedIntensity,
    VariantOutput,
    interpret,
    report_json,
    summary_csv,
)
from energy_footprint.core.carbon import IntensitySource

INTENSITY = ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE)


def _m(variant: str, energy_kwh: float) -> MeasurementResult:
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
        2.0,
        10.0,
        [0.001] * 10,
    )


def fnmr(score: float) -> QualityResult:
    return QualityResult(None, "FNMR@FMR=1e-4", score, higher_is_better=False, negligible=0.001)


def acc(score: float) -> QualityResult:
    return QualityResult(None, "Accuracy", score)


def _int8_report(base: QualityResult, int8: QualityResult) -> str:
    # INT8 saves 20% energy, so the verdict hinges on quality
    variants = [VariantOutput(_m("fp32", 1.0e-6), base), VariantOutput(_m("int8", 0.8e-6), int8)]
    return interpret(EvaluationOutput(INTENSITY, variants))


def test_lower_is_better_metric_counts_an_increase_as_a_drop():
    report = _int8_report(fnmr(0.010), fnmr(0.013))

    assert "FNMR@FMR=1e-4 goes from 0.0100 to 0.0130 (+0.003), a significant drop." in report
    assert "**Verdict: a trade-off.**" in report
    assert "quality drops up to 0.001 as negligible (for FNMR@FMR=1e-4, lower is better" in report


def test_lower_is_better_metric_improving_is_not_a_drop():
    report = _int8_report(fnmr(0.010), fnmr(0.008))

    assert "a negligible change" in report
    assert "**Verdict: INT8 is worth it.**" in report


def test_metric_tolerance_is_used():
    # 0.0015 worse: negligible for accuracy's 0.01, but "small" for a 0.001 tolerance
    assert "a negligible change" in _int8_report(acc(0.9000), acc(0.8985))
    assert "a small drop" in _int8_report(fnmr(0.0100), fnmr(0.0115))


def _several_metrics() -> EvaluationOutput:
    variants = [
        VariantOutput(_m("model-a", 2e-6), qualities=[acc(0.95), fnmr(0.010)]),
        VariantOutput(_m("model-b", 1e-6), qualities=[acc(0.94), fnmr(0.012)]),
    ]
    return EvaluationOutput(INTENSITY, variants)


def test_several_metrics_appear_by_name_everywhere():
    output = _several_metrics()
    report = interpret(output, charts=False)

    assert "## Quality metrics" in report
    assert "| Variant | Accuracy (higher is better) | FNMR@FMR=1e-4 (lower is better) |" in report
    assert "| model-b | 0.9400 | 0.0120 |" in report
    assert "Accuracy 0.9400 vs 0.9500, FNMR@FMR=1e-4 0.0120 vs 0.0100 (lower is better)" in report

    rows = list(csv.DictReader(io.StringIO(summary_csv(output).decode())))
    assert rows[0]["quality_metric"] == "Accuracy"
    assert rows[0]["quality_2_metric"] == "FNMR@FMR=1e-4" and float(rows[1]["quality_2_score"]) == 0.012

    variants = json.loads(report_json(output))["variants"]
    assert variants[0]["quality"] == {"metric": "Accuracy", "score": 0.95}
    assert variants[0]["qualities"][1] == {"metric": "FNMR@FMR=1e-4", "score": 0.01, "higher_is_better": False}


def test_single_metric_adds_no_extra_columns_or_keys():
    output = EvaluationOutput(
        INTENSITY, [VariantOutput(_m("a", 1e-6), acc(0.9)), VariantOutput(_m("b", 2e-6), acc(0.8))]
    )

    assert "## Quality metrics" not in interpret(output)
    assert "quality_2_metric" not in summary_csv(output).decode()
    assert all("qualities" not in v for v in json.loads(report_json(output))["variants"])


def test_metric_missing_for_a_variant_is_reported():
    variants = [
        VariantOutput(_m("model-a", 2e-6), qualities=[acc(0.95), fnmr(0.010)]),
        VariantOutput(_m("model-b", 1e-6), qualities=[acc(0.94)]),
    ]
    report = interpret(EvaluationOutput(INTENSITY, variants))

    assert "- **FNMR@FMR=1e-4** could not be scored for model-b (see the log)." in report
    assert "| model-b | 0.9400 | — |" in report
