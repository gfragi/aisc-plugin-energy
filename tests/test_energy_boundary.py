"""One energy boundary, gross and above-idle energy, per-variant event windows (R10)."""

import importlib

import pytest
from conftest import FAST_CONFIG, load

from energy_footprint.core import EvaluationOutput, ResolvedIntensity, TrackerSettings, VariantOutput
from energy_footprint.core.carbon import IntensitySource
from energy_footprint.core.export import build_events
from energy_footprint.core.measures import measure_rows, per_unit_measure_rows, per_unit_metric_names
from energy_footprint.core.result import MeasurementResult

measure_module = importlib.import_module("energy_footprint.core.measure")
IdleBaseline = measure_module.IdleBaseline
SETTINGS = TrackerSettings(country_iso_code="LUX")


class BusyWorkload:
    unit = "op"

    def prepare(self) -> None:
        pass

    def batches(self) -> list[int]:
        return [2000]

    def run(self, batch: int) -> int:
        return sum(range(batch)) and 1


def _result(energy_kwh: float, gross_kwh: float | None, idle_w: float | None, unit: str = "inference"):
    return MeasurementResult(
        "fp32", 10, 100, 10.0, energy_kwh, energy_kwh, 0.0, 0.0, energy_kwh * 0.1, 50.0, "estimated-tdp", False,
        3.0, 10.0, [0.001] * 10, unit=unit, idle_power_w=idle_w, gross_energy_kwh=gross_kwh,
        gross_emissions_kg=gross_kwh * 0.1 if gross_kwh is not None else None,
    )  # fmt: skip


def _output(*measurements: MeasurementResult) -> EvaluationOutput:
    return EvaluationOutput(
        ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE), [VariantOutput(m) for m in measurements]
    )


def test_above_idle_subtracts_idle_power_over_the_same_time_and_never_goes_below_zero():
    # 10 W for 360 s is 1 Wh
    assert measure_module.above_idle(0.003, 10.0, 360.0) == pytest.approx(0.002)
    assert measure_module.above_idle(0.0005, 10.0, 360.0) == 0.0
    assert measure_module.above_idle(0.003, 0.0, 360.0) == 0.003


def test_an_idle_baseline_without_a_split_counts_all_its_power_as_cpu():
    assert IdleBaseline(5.0, 12.0, 1.0).component_power_w() == (12.0, 0.0, 0.0)
    assert IdleBaseline(5.0, 12.0, 1.0, 9.0, 3.0, 0.0).component_power_w() == (9.0, 3.0, 0.0)


def test_measure_with_an_idle_baseline_reports_above_idle_and_keeps_gross():
    # A small idle power, so the part above idle stays positive whatever the host's model gives
    idle = IdleBaseline(machine_cpu_pct=1.0, power_w=0.01, duration_s=1.0, cpu_power_w=0.008, ram_power_w=0.002)
    m = measure_module.measure(
        BusyWorkload(), SETTINGS, variant="busy", warmup_runs=0, repetitions=1, min_duration_s=0.6, idle=idle
    )

    assert m.gross_energy_kwh is not None and m.gross_energy_kwh >= m.energy_kwh > 0
    assert m.energy_kwh == pytest.approx(m.cpu_energy_kwh + m.ram_energy_kwh + m.gpu_energy_kwh)
    assert m.idle_energy_kwh == pytest.approx(m.gross_energy_kwh - m.energy_kwh)
    assert m.idle_power_w == 0.01
    # Emissions scale with energy; the intensity comes from the gross figures
    assert m.emissions_kg == pytest.approx(m.gross_emissions_kg * m.energy_kwh / m.gross_energy_kwh)
    assert m.carbon_intensity_g_per_kwh == pytest.approx(m.gross_emissions_kg * 1000 / m.gross_energy_kwh)
    assert m.average_power_w == pytest.approx(m.gross_energy_kwh * 3_600_000 / m.duration_s)
    assert m.hardware["tracking_mode"] == "machine"


def test_without_an_idle_baseline_gross_is_the_reported_energy():
    m = _result(1e-6, None, None)
    assert m.gross_kwh == m.energy_kwh and m.idle_energy_kwh == 0.0
    summary = m.summary()
    assert summary["gross_energy_kwh"] == summary["energy_kwh"]
    assert summary["gross_energy_uj_per_inference"] == summary["energy_uj_per_inference"]


def test_onnx_rows_report_above_idle_under_the_existing_names_and_gross_beside_them():
    rows = {r["name"]: r for r in measure_rows(_output(_result(1e-6, 3e-6, 0.72)))}

    assert rows["Energy Consumed"]["score"] == pytest.approx(1e-3)
    assert rows["Gross Energy Consumed"]["score"] == pytest.approx(3e-3)
    assert rows["Gross Energy per Inference"]["score"] == pytest.approx(3e-6 * 3.6e12 / 1000)
    assert rows["Idle Baseline Power"]["score"] == 0.72
    assert "above the idle machine" in rows["Energy per Inference"]["description"]
    assert "CPU package" in rows["Average Power"]["description"]


def test_without_an_idle_baseline_descriptions_dont_claim_above_idle():
    rows = {r["name"]: r for r in measure_rows(_output(_result(1e-6, None, None)))}

    assert "Idle Baseline Power" not in rows
    assert "idle" not in rows["Energy Consumed"]["description"]
    assert rows["CPU Energy"]["description"] == "CPU package share of the total energy"


def test_savings_vs_fp32_compare_above_idle_energy():
    fp32 = _result(2e-6, 4e-6, 1.0)
    int8 = _result(1e-6, 3e-6, 1.0)
    int8.variant = "int8"
    rows = [r for r in measure_rows(_output(fp32, int8)) if r["name"] == "Energy Savings vs FP32"]
    # 50% above idle, though only 25% gross
    assert rows[0]["score"] == pytest.approx(50.0)


def test_per_unit_gross_measures_only_for_measured_runs():
    measured = {r["name"] for r in per_unit_measure_rows(_output(_result(1e-6, 3e-6, 0.72, unit="token")))}
    assert {"Gross Energy Consumed", "Gross Energy per Token"} <= measured
    assert "Gross Energy per Token" in per_unit_metric_names("token", measured=True)
    assert "Gross Energy per Token" not in per_unit_metric_names("token", measured=False)


def test_events_carry_each_variants_window_and_gross_figures():
    fp32 = _result(2e-6, 4e-6, 1.0)
    fp32.started_at, fp32.ended_at = "2026-11-29T10:00:00.000Z", "2026-11-29T10:00:05.000Z"
    int8 = _result(1e-6, 3e-6, 1.0)
    int8.variant, int8.started_at, int8.ended_at = "int8", "2026-11-29T10:00:06.000Z", "2026-11-29T10:00:11.000Z"
    events = build_events(_output(fp32, int8), run_id="r", model="m", dataset="d", version="0")

    assert [(e["started_at"], e["ended_at"]) for e in events] == [
        (fp32.started_at, fp32.ended_at),
        (int8.started_at, int8.ended_at),
    ]
    assert events[0]["metrics"]["gross_energy_kwh"] == 4e-6
    assert events[0]["metrics"]["energy_kwh"] == 2e-6
    assert events[0]["metrics"]["idle_power_w"] == 1.0


def test_the_onnx_plugin_measures_in_machine_mode_with_an_idle_read(plugin, classification_sample, quiet_idle):
    load(plugin, classification_sample)
    output = plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "compare_int8": False})
    m = output.variants[0].measurement
    names = {r.name for r in plugin.export_metrics(output)}

    assert output.settings.tracking_mode == "machine"
    assert m.hardware["tracking_mode"] == "machine"
    assert m.idle_power_w is not None and m.gross_energy_kwh is not None
    assert m.gross_energy_kwh >= m.energy_kwh
    assert {"Gross Energy Consumed", "Gross Energy per Inference", "Idle Baseline Power"} <= names
    assert names <= set(plugin.get_metrics())


def test_a_saved_config_with_the_old_tracking_mode_still_loads(plugin):
    config = plugin.validate_config_form_data({**FAST_CONFIG, "tracking_mode": "process"})
    assert not hasattr(config, "tracking_mode")


def test_an_idle_reading_as_high_as_the_run_marks_the_variant_unreliable():
    # Far more idle power than any desktop draws: the CPU part above idle floors to 0
    idle = IdleBaseline(machine_cpu_pct=1.0, power_w=5000.0, duration_s=1.0, cpu_power_w=5000.0, ram_power_w=0.0)
    m = measure_module.measure(
        BusyWorkload(),
        SETTINGS,
        variant="busy",
        warmup_runs=0,
        repetitions=1,
        min_duration_s=0.6,
        idle=idle,
        # Only the idle reading may make it unreliable here, not the desktop's own load
        contention_threshold_pct=100,
    )

    assert m.idle_reached_run and m.cpu_energy_kwh == 0.0
    assert m.contention and not m.busy_background
    assert "idle_reached_run" not in m.summary()

    from energy_footprint.core import interpret
    from energy_footprint.core.measures import contention_error

    error = contention_error(m)
    assert error.startswith("Unreliable: the idle machine drew 5000.0 W") and "busy" in error
    output = _output(m)
    rows = {r["name"]: r for r in measure_rows(output)}
    assert rows["Energy per Inference"]["error"] == error
    assert rows["Energy per Inference"]["dimensions"]["contention"] is True
    assert rows["Carbon Intensity"]["error"] is None
    report = interpret(output, charts=False)
    assert "**Not reliable (busy).** The idle machine drew 5000.0 W" in report
    assert "**Reliable.**" not in report
    assert build_events(output, run_id="r", model="m", dataset="d", version="0")[0]["reliable"] is False


def test_a_normal_idle_reading_leaves_the_variant_reliable():
    idle = IdleBaseline(machine_cpu_pct=1.0, power_w=0.01, duration_s=1.0, cpu_power_w=0.01, ram_power_w=0.0)
    m = measure_module.measure(
        BusyWorkload(), SETTINGS, variant="busy", warmup_runs=0, repetitions=1, min_duration_s=0.6, idle=idle
    )
    assert not m.idle_reached_run


def test_savings_are_still_reported_unreliable_when_fp32_has_no_energy_above_idle():
    fp32 = _result(0.0, 3e-6, 1.0)
    fp32.idle_reached_run = True
    int8 = _result(1e-6, 3e-6, 1.0)
    int8.variant = "int8"
    rows = [r for r in measure_rows(_output(fp32, int8)) if r["name"] == "Energy Savings vs FP32"]

    assert len(rows) == 1 and rows[0]["score"] == 0.0
    assert rows[0]["error"].startswith("Unreliable: the idle machine drew 1.0 W") and "fp32" in rows[0]["error"]
