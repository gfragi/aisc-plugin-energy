"""Measures, reports and monitoring events of per-token / per-request runs (e.g. an LLM), estimated or measured.

ONNX ("inference") outputs don't change: tests/test_contract.py and the existing report and export tests.
"""

import csv
import io
import json
from types import SimpleNamespace

import pytest

from energy_footprint.core import (
    EvaluationOutput,
    ResolvedIntensity,
    VariantOutput,
    interpret,
    report_json,
    summary_csv,
)
from energy_footprint.core.carbon import IntensitySource
from energy_footprint.core.export import build_events
from energy_footprint.core.measures import per_unit_measure_rows, per_unit_metric_names
from energy_footprint.core.result import MeasurementResult

BASIS = {
    "description": "EcoLogits LLM inference model, for a 3B model on H100 GPUs.",
    "method": "ecologits",
    "model_size_b_params": 3.0,
    "model_size_source": "guessed from the model name",
    "gpus": 1,
    "pue": 1.2,
}
DETAILS = {"requests": 20, "input_tokens": 312, "output_tokens": 4000, "served_models": ["llama3.2:3b"]}


def run(unit="token", *, estimated=True, idle_cpu=None, idle_power=None, background=0.0) -> MeasurementResult:
    units = 4000 if unit == "token" else 20
    return MeasurementResult(
        variant="llama3.2:3b",
        passes=1,
        rows=units,
        duration_s=40.0,
        energy_kwh=4000 * 0.3 / 3_600_000,  # 0.3 J per token
        cpu_energy_kwh=0.0,
        ram_energy_kwh=0.0,
        gpu_energy_kwh=0.0,
        emissions_kg=4000 * 0.3 / 3_600_000 * 0.105,
        cpu_utilization_pct=0.5,
        measurement_mode="estimated-per-token" if estimated else "estimated-tdp",
        gpu_tracked=False,
        background_cpu_pct=background,
        contention_threshold_pct=10.0,
        batch_latencies_s=[2.0] * 19 + [4.0],
        units=units,
        unit=unit,
        idle_cpu_pct=idle_cpu,
        idle_power_w=idle_power,
        estimate_basis=BASIS if estimated else None,
        hardware={"cpu_model": "VirtualApple @ 2.50GHz"},
    )


def output(m: MeasurementResult, **kwargs) -> EvaluationOutput:
    return EvaluationOutput(
        ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE), [VariantOutput(m, details=DETAILS)], **kwargs
    )


def rows_by_name(o: EvaluationOutput) -> dict[str, dict]:
    return {r["name"]: r for r in per_unit_measure_rows(o)}


def test_estimated_token_rows_say_estimated_and_leave_out_local_figures():
    rows = rows_by_name(output(run()))

    assert (
        list(rows)
        == per_unit_metric_names("token", measured=False)
        == [
            "Energy Consumed",
            "Energy per Token",
            "CO2 Emissions",
            "Emissions per Token",
            "Mean Latency",
            "P95 Latency",
            "Throughput",
            "Requests",
            "Output Tokens",
            "Input Tokens",
            "Carbon Intensity",
        ]
    )
    energy = rows["Energy per Token"]
    assert energy["unit"] == "J" and energy["score"] == pytest.approx(0.3)
    assert energy["description"].endswith("(estimated, not measured)")
    assert energy["dimensions"]["measurement_mode"] == "estimated-per-token"
    assert rows["Emissions per Token"]["unit"] == "µg CO2eq"
    assert rows["Emissions per Token"]["score"] == pytest.approx(0.3 / 3_600_000 * 0.105 * 1e9)
    assert rows["Mean Latency"]["unit"] == "s" and rows["Mean Latency"]["score"] == pytest.approx(2.1)
    assert rows["Throughput"]["unit"] == "tokens/s" and rows["Throughput"]["score"] == pytest.approx(4000 / 42)
    assert rows["Input Tokens"]["score"] == 312
    assert all(r["error"] is None for r in rows.values())


def test_request_unit_names_follow_the_unit():
    rows = rows_by_name(output(run("request")))
    assert rows["Energy per Request"]["score"] == pytest.approx(4000 * 0.3 / 20)
    assert rows["Throughput"]["unit"] == "requests/s"
    assert "Energy per Token" not in rows


def test_measured_rows_with_an_idle_baseline_judge_contention_on_it():
    m = run(estimated=False, idle_cpu=25.0, idle_power=8.0, background=25.0)
    rows = rows_by_name(output(m))

    assert set(per_unit_metric_names("token", measured=True)) == set(rows)
    assert rows["Idle Baseline Power"]["score"] == 8.0
    assert rows["Background CPU Load"]["description"].startswith("Machine CPU use before measuring")
    assert rows["Energy per Token"]["error"].startswith("Unreliable: other work used 25%")
    assert "(estimated" not in rows["Energy per Token"]["description"]
    assert rows["Carbon Intensity"]["error"] is None
    reliable = rows["Reliable Measurements"]
    assert reliable["score"] == 0 and "idle CPU use under 10%" in reliable["description"]
    assert "variant" not in reliable["dimensions"]


def test_the_report_opens_with_the_estimate_and_its_inputs():
    config = SimpleNamespace(
        location="remote",
        prompt_template="Q: {{question}}\nA:",
        max_tokens=256,
        functional_unit="token",
        warmup_requests=2,
        repetitions=1,
        min_duration_seconds=5,
        idle_baseline_seconds=10,
    )
    report = interpret(output(run(), config=config), charts=False)

    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert headings[:3] == ["# What these results mean", "## Estimated, not measured", "## Can you trust them?"]
    assert "**llama3.2:3b**: EcoLogits LLM inference model" in report
    assert "| model size source | guessed from the model name |" in report
    assert "are estimates, not measurements" in report
    assert "estimated per output token from a model of the serving hardware, not measured" in report
    assert "comparisons between variants mostly reflect run time" not in report
    assert "| 0.3 J |" in report and "| 2.1 s |" in report and "| 83.3 kWh | 8.75 kg |" in report
    assert "Here the per-token values are scaled" in report and "Mean latency per call" in report
    assert "1 pass in" in report and "VirtualApple" not in report
    assert "20 requests, 312 input tokens, 4,000 output tokens (served by llama3.2:3b)" in report
    assert "| Where the model runs | remote |" in report
    assert "`Q: {{question}} A:`" in report
    # The minimum time doesn't apply to estimates, and neither does the idle baseline
    assert "use 30-60 s" not in report and "Idle baseline" not in report


def test_a_measured_report_explains_the_idle_baseline():
    m = run(estimated=False, idle_cpu=3.0, idle_power=8.0, background=3.0)
    report = interpret(output(m), charts=False)

    assert "## Estimated, not measured" not in report
    assert "Before measuring, with no requests, the machine used at most 3%" in report
    share = 8.0 * 40.0 / (4000 * 0.3) * 100
    assert f"includes this idle draw, about {share:.0f}% of it" in report


def test_csv_and_json_carry_the_basis_details_and_idle_figures():
    m = run(estimated=False, idle_cpu=3.0, idle_power=8.0)
    o = output(m)
    row = next(csv.DictReader(io.StringIO(summary_csv(o).decode())))
    assert row["idle_power_w"] == "8.0" and row["input_tokens"] == "312" and row["served_models"] == "llama3.2:3b"

    estimated = output(run())
    row = next(csv.DictReader(io.StringIO(summary_csv(estimated).decode())))
    assert row["estimate_method"] == "ecologits" and row["estimate_gpus"] == "1"
    variant = json.loads(report_json(estimated))["variants"][0]
    assert variant["estimate_basis"] == BASIS and variant["details"] == DETAILS
    assert json.loads(report_json(estimated))["unit"] == "token"


def test_events_use_per_unit_keys_and_carry_the_basis():
    (event,) = build_events(output(run()), run_id="r", model="llama3.2:3b", dataset="prompts:builtin", version="0.1.0")

    assert event["unit"] == "token" and event["measurement_mode"] == "estimated-per-token"
    assert set(event["metrics"]) == {
        "energy_j_per_token",
        "emissions_ug_per_token",
        "energy_kwh",
        "emissions_kg",
        "mean_latency_s",
        "p95_latency_s",
        "tokens_per_s",
        "carbon_intensity_g_per_kwh",
        "requests",
        "input_tokens",
        "output_tokens",
    }
    assert event["metrics"]["energy_j_per_token"] == pytest.approx(0.3)
    assert all(isinstance(v, float) for v in event["metrics"].values())
    assert event["estimate_basis"]["method"] == "ecologits" and event["estimate_basis"]["gpus"] == 1


def test_measured_events_add_power_and_background_but_no_basis():
    m = run(estimated=False, idle_cpu=3.0, idle_power=8.0, background=3.0)
    (event,) = build_events(output(m), run_id="r", model="m", dataset="d", version="0.1.0")
    assert {"average_power_w", "background_cpu_pct", "idle_power_w"} <= set(event["metrics"])
    assert "estimate_basis" not in event and event["reliable"] is True
