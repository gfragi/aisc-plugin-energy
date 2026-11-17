"""Events for an external monitoring system (R8): payload shape, names and times."""

import importlib
import json
import re

from energy_footprint.core import (
    EvaluationOutput,
    MeasurementResult,
    QualityResult,
    ResolvedIntensity,
    TrackerSettings,
    VariantOutput,
)
from energy_footprint.core.carbon import IntensitySource
from energy_footprint.core.export import METRIC_KEYS, build_events, fingerprint, slug

measure_module = importlib.import_module("energy_footprint.core.measure")
ISO_UTC = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")


def _m(variant, energy_kwh, background, started, ended):
    return MeasurementResult(
        variant, 10, 100, 1.0, energy_kwh, energy_kwh, 0.0, 0.0, 1e-6, 50.0, "estimated-tdp", False,
        background, 10.0, [0.001] * 10, started_at=started, ended_at=ended,
    )  # fmt: skip


def _output():
    return EvaluationOutput(
        ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE),
        [
            VariantOutput(
                _m("fp32", 2e-6, 3, "2026-11-08T17:00:00.000Z", "2026-11-08T17:00:05.000Z"),
                qualities=[QualityResult(None, "Accuracy", 0.937), QualityResult(None, "R²", 0.5)],
            ),
            VariantOutput(
                _m("int8", 1e-6, 40, "2026-11-08T17:00:06.000Z", "2026-11-08T17:00:11.000Z"),
                QualityResult(None, "Accuracy", 0.936),
            ),
        ],
    )


def _events():
    return build_events(_output(), run_id="run-1", model="onnx:3f9a2c1b", dataset="csv:91c0e4aa", version="0.2.0")


def test_one_event_per_variant_with_the_sandbox_fields():
    events = _events()

    assert [e["variant"] for e in events] == ["fp32", "int8"]
    for e in events:
        assert {"run_id", "model", "dataset", "started_at", "ended_at", "metrics"} <= set(e)
        assert e["run_id"] == "run-1" and e["source"] == "energy-footprint" and e["source_version"] == "0.2.0"
        # The run's span: first start to last end, the same on every event
        assert (e["started_at"], e["ended_at"]) == ("2026-11-08T17:00:00.000Z", "2026-11-08T17:00:11.000Z")
        assert set(METRIC_KEYS) <= set(e["metrics"])


def test_metrics_are_plain_numbers_and_honest_labels():
    fp32, int8 = _events()

    assert fp32["metrics"]["energy_uj_per_inference"] == 2e-6 * 3.6e12 / 1000
    assert fp32["metrics"]["accuracy"] == 0.937 and fp32["metrics"]["r2"] == 0.5
    assert "energy_savings_vs_fp32_pct" not in fp32["metrics"]
    assert int8["metrics"]["energy_savings_vs_fp32_pct"] == 50.0
    assert fp32["reliable"] is True and int8["reliable"] is False
    assert fp32["unit"] == "inference" and fp32["measurement_mode"] == "estimated-tdp"
    assert fp32["intensity_source"] == "country-average"
    # Serialises without custom encoders, and flattens to clean keys
    body = json.loads(json.dumps(fp32))
    assert all(isinstance(v, int | float) for v in body["metrics"].values())


def test_slug_and_fingerprint():
    assert slug("Accuracy") == "accuracy"
    assert slug("R²") == "r2"
    assert slug("FNMR@FMR=1e-4") == "fnmr_fmr_1e_4"
    assert slug("Error rate") == "error_rate"
    assert slug("!!!") == "metric"
    assert fingerprint("onnx", b"model bytes") == fingerprint("onnx", b"model bytes")
    assert re.fullmatch(r"onnx:[0-9a-f]{8}", fingerprint("onnx", b"model bytes"))


def test_quality_metric_named_like_a_figure_is_prefixed():
    output = _output()
    output.variants[0].qualities.append(QualityResult(None, "Throughput", 1.0))
    metrics = build_events(output, run_id="r", model="m", dataset="d", version="v")[0]["metrics"]

    assert metrics["quality_throughput"] == 1.0
    assert metrics["throughput"] == output.variants[0].measurement.throughput  # the measured figure is kept


class _Tiny:
    unit = "op"

    def prepare(self):
        pass

    def batches(self):
        return [1]

    def run(self, batch):
        return 1


def test_measure_records_the_measured_window_in_utc():
    m = measure_module.measure(
        _Tiny(), TrackerSettings("LUX"), variant="t", warmup_runs=0, repetitions=1, min_duration_s=0.05
    )

    assert ISO_UTC.match(m.started_at) and ISO_UTC.match(m.ended_at)
    assert m.started_at < m.ended_at
    assert "started_at" not in m.summary() and "ended_at" not in m.summary()
