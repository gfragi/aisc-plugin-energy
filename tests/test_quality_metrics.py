"""Pluggable quality metrics (R6): built-ins, custom metrics, several per run."""

import logging

import numpy as np
import pytest

from energy_footprint.adapters.callable import CallableVariant
from energy_footprint.core import (
    R2,
    Accuracy,
    MetricFunction,
    QualityMetric,
    QualityResult,
    TaskQuality,
    TaskType,
    TrackerSettings,
    VariantOutput,
    compute_quality,
    measure_variants,
)

SETTINGS = TrackerSettings(country_iso_code="LUX")
FAST = {"warmup_runs": 0, "repetitions": 1, "min_duration_s": 0.0}


class _Predicts:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self):
        return self.predictions


def test_built_in_metrics_match_compute_quality():
    y_class, p_class = np.array([0, 1, 1, 0, 1]), np.array([0, 1, 0, 0, 1])
    y_reg, p_reg = np.array([1.5, 2.25, 3.75, 4.1]), np.array([1.4, 2.5, 3.5, 4.0])

    for metric, y, p in ((Accuracy(y_class), y_class, p_class), (R2(y_reg), y_reg, p_reg)):
        expected = compute_quality(y, p, metric.task)
        assert metric.score(_Predicts(p)) == expected.score
        assert metric.name == expected.metric
    assert TaskQuality(y_class).name == "Accuracy"  # task inferred, as compute_quality does
    assert TaskQuality(y_reg).name == "R²"
    assert all(isinstance(m, QualityMetric) for m in (Accuracy(y_class), R2(y_reg)))


def test_custom_metric_carries_name_direction_and_tolerance():
    metric = MetricFunction("FNMR@FMR=1e-4", lambda workload: 0.012, higher_is_better=False, negligible=0.001)
    assert isinstance(metric, QualityMetric)

    [output] = measure_variants([CallableVariant("sdk", sum, [1, 2, 3])], SETTINGS, quality=[metric], **FAST)

    assert output.quality == QualityResult(None, "FNMR@FMR=1e-4", 0.012, higher_is_better=False, negligible=0.001)


def test_several_metrics_keep_their_order_and_the_first_is_primary():
    y = np.array([3, 1, 2])
    metrics = [
        MetricFunction("Rank-1", lambda w: 0.9),
        Accuracy(y),
        MetricFunction("Calls", lambda w: len(w.predict())),
    ]

    [output] = measure_variants([CallableVariant("v", lambda batch: batch, y)], SETTINGS, quality=metrics, **FAST)

    assert [q.metric for q in output.qualities] == ["Rank-1", "Accuracy", "Calls"]
    assert output.quality.metric == "Rank-1"
    assert output.qualities[1].score == 1.0  # predict() returns y itself
    assert output.qualities[1].task == TaskType.CLASSIFICATION


def test_a_failing_metric_is_logged_and_left_out(caplog):
    def broken(workload):
        raise RuntimeError("SDK not licensed")

    with caplog.at_level(logging.ERROR):
        [output] = measure_variants(
            [CallableVariant("v", sum, [1, 2])],
            SETTINGS,
            quality=[MetricFunction("Broken", broken), MetricFunction("Fine", lambda w: 1.0)],
            **FAST,
        )

    assert [q.metric for q in output.qualities] == ["Fine"]
    assert "Quality metric 'Broken' failed for variant 'v'" in caplog.text


def test_variant_output_keeps_the_old_call_form():
    result = QualityResult(TaskType.CLASSIFICATION, "Accuracy", 0.9)
    [measured] = measure_variants([CallableVariant("v", sum, [1])], SETTINGS, **FAST)

    old = VariantOutput(measured.measurement, result)
    assert old.quality is result and old.qualities == [result]
    assert VariantOutput(measured.measurement).quality is None


def test_callable_workload_predicts_on_all_data():
    workload = CallableVariant("v", lambda batch: [x * 2 for x in batch], [1, 2, 3], batch_size=1).build()
    assert workload.predict() == [2, 4, 6]
    with pytest.raises(ValueError, match="no data"):
        type(workload)(sum, [[1]]).predict()
