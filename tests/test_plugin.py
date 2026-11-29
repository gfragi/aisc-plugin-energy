import io
import logging
import multiprocessing
import os
import time

import numpy as np
import pandas as pd
import pytest
from conftest import FAST_CONFIG, load

from energy_footprint.core.carbon import IntensitySource

# The ONNX plugin's runs here are 0.2 s, shorter than CodeCarbon's sampling: a real idle read on a busy desktop can
# come out as high as the run and mark it unreliable (tested in test_energy_boundary.py). These tests check the
# plugin's plumbing, so they get a fixed, quiet idle reading.
pytestmark = pytest.mark.usefixtures("quiet_idle")


def by_name(measures, name, variant=None):
    return [m for m in measures if m.name == name and (variant is None or m.dimensions["variant"] == variant)]


def test_plugin_metadata(plugin):
    assert plugin.display_name == "Inference Energy & Carbon Footprint"
    assert plugin.display_icon == "eco"
    assert [d.name for d in plugin.input_definitions] == ["test-dataset", "model"]
    keys = {d.key for d in plugin.project_config_definitions}
    assert "electricity_maps_api_token" in keys
    assert all(not d.required for d in plugin.project_config_definitions)


def test_parse_config_and_target_dropdown(plugin, classification_sample):
    config = plugin.parse_config_from_dataset(classification_sample[1])
    assert config["dataset_columns"][-1] == "target"

    _, schema, _ = plugin.on_config_change(plugin.validate_config_form_data(config))
    assert schema["properties"]["target_feature"]["enum"] == ["", *config["dataset_columns"]]


def test_evaluate_classification_with_int8(plugin, classification_sample):
    load(plugin, classification_sample)
    config = {**FAST_CONFIG, "target_feature": "target", "carbon_intensity_g_per_kwh": 100.0}
    output = plugin.evaluate(config)
    measures = plugin.export_metrics(output)

    assert {m.name for m in measures} <= set(plugin.get_metrics())
    assert {m.dimensions.get("variant") for m in measures} == {"fp32", "int8", None}

    for variant in ("fp32", "int8"):
        energy = by_name(measures, "Energy Consumed", variant)[0]
        emissions = by_name(measures, "CO2 Emissions", variant)[0]
        assert energy.score > 0
        assert by_name(measures, "Mean Latency", variant)[0].score > 0
        assert by_name(measures, "Throughput", variant)[0].score > 0
        # User intensity: emissions are exactly energy x intensity (Wh x g/kWh = mg)
        assert emissions.score == pytest.approx(energy.score * 100.0, rel=1e-6)
        assert emissions.dimensions["intensity_source"] == IntensitySource.USER.value
        assert emissions.dimensions["measurement_mode"].startswith(("measured-", "estimated-"))

    quality = by_name(measures, "Model Quality", "fp32")[0]
    assert quality.description == "Accuracy"
    assert 0.5 < quality.score <= 1.0
    assert by_name(measures, "Energy Savings vs FP32", "int8")
    assert by_name(measures, "Quality Delta vs FP32", "int8")


def test_evaluate_regression_without_int8(plugin, regression_sample):
    load(plugin, regression_sample)
    output = plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "compare_int8": False})
    measures = plugin.export_metrics(output)

    assert {m.dimensions.get("variant") for m in measures} == {"fp32", None}
    assert by_name(measures, "Model Quality")[0].description == "R²"
    assert not by_name(measures, "Energy Savings vs FP32")


def test_no_target_means_no_quality(plugin, classification_sample):
    load(plugin, classification_sample)
    # Without a target the target column would be fed to the model, so drop it from the dataset
    df = pd.read_csv(io.BytesIO(classification_sample[1])).drop(columns=["target"])
    plugin.set_input_content("test-dataset", df.to_csv(index=False).encode())

    measures = plugin.export_metrics(plugin.evaluate({**FAST_CONFIG, "compare_int8": False}))
    assert not by_name(measures, "Model Quality")
    assert by_name(measures, "Carbon Intensity")[0].dimensions["intensity_source"] == "country-average"


def test_country_average_uses_project_country(plugin, classification_sample):
    load(plugin, classification_sample)
    plugin._set_project_settings({"energy_country_iso_code": "FRA"})
    output = plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "compare_int8": False})
    fra = output.variants[0].measurement

    plugin._set_project_settings({"energy_country_iso_code": "POL"})
    pol = plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "compare_int8": False}).variants[0].measurement

    assert fra.hardware["country_iso_code"] == "FRA"
    # France's grid (nuclear) is far cleaner than Poland's (coal)
    assert fra.carbon_intensity_g_per_kwh < pol.carbon_intensity_g_per_kwh


def test_missing_target_column_raises(plugin, classification_sample):
    load(plugin, classification_sample)
    with pytest.raises(ValueError, match="not in the dataset"):
        plugin.evaluate({**FAST_CONFIG, "target_feature": "nope"})


def test_artifacts_uploaded(plugin, classification_sample):
    uploaded = {}
    plugin._set_artifact_callback(lambda name, content: uploaded.update({name: content}))
    load(plugin, classification_sample)
    plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "compare_int8": False})
    assert set(uploaded) == {"results_interpretation.md", "energy_summary.csv", "energy_report.json"}
    assert b"energy_uj_per_inference" in uploaded["energy_summary.csv"]


def test_interpretation_explains_the_run(plugin, classification_sample):
    uploaded = {}
    plugin._set_artifact_callback(lambda name, content: uploaded.update({name: content}))
    load(plugin, classification_sample)
    plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "contention_threshold_pct": 100})
    report = uploaded["results_interpretation.md"].decode()

    assert report.startswith("# What these results mean")
    assert "**Reliable.**" in report
    assert "## Should you use INT8?" in report
    assert "**Verdict:" in report
    assert "Accuracy goes from" in report
    assert "| fp32 |" in report and "| int8 |" in report
    assert "## Settings used" in report
    assert "| Target column | target |" in report
    assert "| Contention threshold | 100% |" in report


def test_interpretation_warns_when_contended():
    from energy_footprint.core.carbon import ResolvedIntensity
    from energy_footprint.core.report import interpret
    from energy_footprint.core.result import EvaluationOutput, MeasurementResult, VariantOutput

    def result(variant, energy_kwh, background):
        return MeasurementResult(
            variant, 10, 100, 1.0, energy_kwh, energy_kwh, 0.0, 0.0, 1e-6, 50.0, "estimated-tdp", False, background
        )

    output = EvaluationOutput(
        ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE),
        [VariantOutput(result("fp32", 1e-6, 29)), VariantOutput(result("int8", 2.6e-6, 3))],
    )
    report = interpret(output)
    assert "**Not reliable.**" in report
    assert "29% of the machine's CPU during fp32" in report
    assert "160% more energy" in report
    assert "**Provisional verdict (results not reliable): keep FP32.**" in report


def test_third_party_notices_are_quiet(plugin, classification_sample, caplog):
    caplog.set_level(logging.INFO)
    load(plugin, classification_sample)
    plugin.evaluate({**FAST_CONFIG, "target_feature": "target"})

    sources = {r.name for r in caplog.records} | {r.pathname for r in caplog.records}
    assert not any("onnxruntime" in s or s.startswith("codecarbon") for s in sources)
    # The plugin's own progress logs are kept
    assert any("kWh over" in r.getMessage() for r in caplog.records)


def _burn_cpu(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_contention_flagged_under_background_load(plugin, classification_sample):
    load(plugin, classification_sample)
    # Simulate other plugins running in parallel: busy processes on a quarter of the cores (at least 2)
    burners = [
        multiprocessing.Process(target=_burn_cpu, args=(5.0,)) for _ in range(max(2, (os.cpu_count() or 4) // 4))
    ]
    for p in burners:
        p.start()
    try:
        output = plugin.evaluate(
            {**FAST_CONFIG, "target_feature": "target", "compare_int8": False, "min_duration_seconds": 1.0}
        )
    finally:
        for p in burners:
            p.terminate()
            p.join()

    measurement = output.variants[0].measurement
    assert measurement.background_cpu_pct > 10
    assert measurement.contention
    measures = plugin.export_metrics(output)
    assert all(m.dimensions["contention"] is True for m in measures)
    assert by_name(measures, "Background CPU Load")[0].score == pytest.approx(measurement.background_cpu_pct)

    # Users see it in the results table's Error column and on the KPI card
    errors = {m.name: m.error for m in measures}
    assert errors["Energy per Inference"].startswith("Unreliable: other work used")
    assert errors["Mean Latency"] == errors["Energy per Inference"]
    assert errors["Model Quality"] is None
    assert errors["Background CPU Load"] is None
    assert by_name(measures, "Reliable Measurements")[0].score == 0.0


def test_contention_threshold_is_configurable(plugin, classification_sample):
    load(plugin, classification_sample)
    config = {**FAST_CONFIG, "target_feature": "target", "compare_int8": False, "contention_threshold_pct": 100}
    measurement = plugin.evaluate(config).variants[0].measurement
    # Background load can never exceed 100% of the machine, so nothing is flagged
    assert measurement.contention_threshold_pct == 100
    assert not measurement.contention
    measures = plugin.export_metrics(plugin.evaluate(config))
    assert all(m.error is None for m in measures)
    assert by_name(measures, "Reliable Measurements")[0].score == 1.0


def test_energy_savings_unreliable_when_either_variant_contended():
    from energy_footprint.core.result import MeasurementResult
    from energy_footprint.frontends.aisc_plugin import contention_error

    def result(variant, background):
        return MeasurementResult(variant, 1, 1, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 50.0, "estimated-tdp", False, background)

    assert contention_error(result("fp32", 2), result("int8", 3)) is None
    error = contention_error(result("fp32", 29), result("int8", 3))
    assert "29%" in error and "fp32" in error


def test_visualizations_reference_known_metrics(plugin):
    metrics = set(plugin.get_metrics())
    for viz in plugin.get_metric_visualizations({"target_feature": "target", "compare_int8": True}):
        assert set(viz.metrics) <= metrics


def test_progress_reported(plugin, classification_sample):
    progress = []
    plugin._set_progress_callback(progress.append)
    load(plugin, classification_sample)
    plugin.evaluate({**FAST_CONFIG, "compare_int8": True, "target_feature": "target"})
    values = [p.progress for p in progress]
    assert values == sorted(values) and values[-1] == pytest.approx(1.0)
    assert np.all(np.array(values) <= 1.0)
    # Throttled: roughly one event per 0.5 s per variant, not one per pass
    assert len(progress) < 20


def test_mismatched_model_and_dataset_explains_the_problem(plugin, classification_sample, regression_sample):
    # The pair from the first AISC run: classification model (12 inputs) with the regression dataset (8 features)
    plugin.set_input_content("model", classification_sample[0])
    plugin.set_input_content("test-dataset", regression_sample[1])
    with pytest.raises(ValueError) as error:
        plugin.evaluate({**FAST_CONFIG, "target_feature": "target"})
    message = str(error.value)
    assert "don't match" in message
    assert "expects 12 features" in message
    assert "has 8 feature columns (feature_0, feature_1, feature_2, feature_3, feature_4, … feature_7" in message


def test_units_counted_per_row_with_uneven_batches(plugin, classification_sample):
    load(plugin, classification_sample)
    # 500 rows in batches of 64: the last batch is smaller
    output = plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "compare_int8": False, "batch_size": 64})
    m = output.variants[0].measurement
    assert m.rows == 500
    assert m.units == m.passes * m.rows
    assert m.inferences == m.units
    assert m.unit == "inference"
