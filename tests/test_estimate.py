"""core.estimate (energy of work we can't measure, e.g. a remote LLM), the idle baseline and the
country-average lookup used by estimates."""

import importlib
from types import SimpleNamespace

import pytest

from energy_footprint.core.carbon import country_average_g_per_kwh
from energy_footprint.core.estimate import (
    PerUnitEnergy,
    estimate,
    generation_latency_s,
    gpus_needed,
    llm_energy_wh,
)
from energy_footprint.core.measure import IdleBaseline, TrackerSettings, idle_baseline

measure_module = importlib.import_module("energy_footprint.core.measure")
SETTINGS = TrackerSettings(country_iso_code="LUX")


class Requests:
    """Three "requests" of 10, 20 and 30 tokens each pass."""

    unit = "token"

    def prepare(self) -> None:
        self.calls = 0

    def batches(self) -> list[int]:
        return [10, 20, 30]

    def run(self, tokens: int) -> int:
        self.calls += 1
        return tokens


@pytest.mark.parametrize(("params_b", "gpus"), [(3, 1), (30, 1), (70, 4), (405, 16)])
def test_gpu_count_holds_the_16_bit_weights_rounded_up_to_a_power_of_two(params_b, gpus):
    # 1.2 x params x 2 bytes over 80 GB: 7.2 -> 1, 72 -> 1, 168 -> 3 -> 4, 972 -> 13 -> 16
    assert gpus_needed(params_b) == gpus


def test_llm_energy_follows_ecologits_by_hand():
    # 3B dense, 100 output tokens, request took 5 s:
    # GPU: 1.17e-6 * exp(-0.0112 * 64) * 3 + 4.05e-5 = 4.22137e-5 Wh/token -> 4.22137e-3 Wh, 1 GPU
    # latency model: (6.78e-4 * 3 + 3.12e-4 * 64 + 1.94e-2) * 100 = 4.1402 s < 5 s
    # server: 4.1402 / 3600 * 1200 * 1/8 / 64 = 2.69544e-3 Wh; PUE 1.2
    expected = 1.2 * (2.69544e-3 + 4.22137e-3)
    assert llm_energy_wh(3, 100, 5.0) == pytest.approx(expected, rel=1e-4)
    assert llm_energy_wh(3, 100, 5.0, pue=1.0) == pytest.approx(expected / 1.2, rel=1e-4)


def test_measured_latency_bounds_the_generation_time():
    assert generation_latency_s(3, 100, 1.0) == 1.0
    assert generation_latency_s(3, 100, 60.0) == pytest.approx(4.1402)


def test_a_mixture_of_experts_counts_gpus_by_total_and_energy_by_active_parameters():
    dense = llm_energy_wh(13, 100, 10.0)
    moe = llm_energy_wh(13, 100, 10.0, total_params_b=47)
    assert gpus_needed(47) == 2
    assert moe > dense


def test_estimate_times_the_work_and_labels_the_result():
    workload = Requests()
    m = estimate(
        workload,
        variant="remote",
        energy_wh=PerUnitEnergy(0.001),
        intensity_g_per_kwh=200.0,
        basis={"method": "user-wh-per-unit", "wh_per_unit": 0.001},
        warmup_runs=1,
        repetitions=2,
    )

    assert workload.calls == 9  # one warm-up pass, two timed passes
    assert m.measurement_mode == "estimated-per-token"
    assert m.unit == "token"
    assert m.units == 120 and m.passes == 2 and m.rows == 60
    assert m.energy_kwh == pytest.approx(120 * 0.001 / 1000)
    assert m.emissions_kg == pytest.approx(m.energy_kwh * 200 / 1000)
    assert m.carbon_intensity_g_per_kwh == pytest.approx(200.0)
    assert m.latency_count == 6 and len(m.batch_latencies_s) == 6
    assert not m.contention
    assert m.estimate_basis == {"method": "user-wh-per-unit", "wh_per_unit": 0.001}
    assert m.started_at and m.ended_at
    # The basis and idle CPU stay out of the reports' keys; idle power is a report key (R10), empty for an estimate
    for key in ("estimate_basis", "idle_cpu_pct"):
        assert key not in m.summary()
    assert m.summary()["idle_power_w"] is None
    assert m.summary()["gross_energy_kwh"] == m.energy_kwh


def test_estimate_passes_each_batch_its_units_and_latency():
    seen = []
    estimate(
        Requests(),
        variant="remote",
        energy_wh=lambda units, latency: seen.append((units, latency)) or 0.0,
        intensity_g_per_kwh=100.0,
        basis={},
        warmup_runs=0,
    )
    assert [u for u, _ in seen] == [10, 20, 30]
    assert all(latency >= 0 for _, latency in seen)


def test_idle_baseline_reads_the_machine_without_our_work():
    baseline = idle_baseline(SETTINGS, 0.6)
    assert 0 <= baseline.machine_cpu_pct <= 100
    assert baseline.power_w >= 0
    assert baseline.duration_s >= 0.5


@pytest.mark.parametrize(("busy_after", "expected"), [(9.999999999, 0.0), (21.0, 100.0)])
def test_idle_baseline_clamps_cpu_percentage(monkeypatch, busy_after, expected):
    data = SimpleNamespace(duration=1.0, energy_consumed=0.0, cpu_energy=0.0, ram_energy=0.0, gpu_energy=0.0)
    tracker = SimpleNamespace(start=lambda: None, stop=lambda: None, final_emissions_data=data)
    monkeypatch.setattr(measure_module, "create_tracker", lambda settings: tracker)
    cpu_times = iter([(10.0, 100.0), (busy_after, 110.0)])
    monkeypatch.setattr(measure_module, "_machine_cpu_seconds", lambda times: next(cpu_times))
    monkeypatch.setattr(measure_module.time, "sleep", lambda seconds: None)

    assert idle_baseline(SETTINGS, 0.6).machine_cpu_pct == expected


def test_background_load_comes_from_the_idle_baseline_when_given():
    baseline = IdleBaseline(machine_cpu_pct=42.0, power_w=7.5, duration_s=1.0)
    m = measure_module.measure(
        Requests(),
        SETTINGS,
        variant="local",
        warmup_runs=0,
        repetitions=1,
        min_duration_s=0.2,
        contention_threshold_pct=10,
        background_from=baseline,
    )
    assert m.background_cpu_pct == 42.0
    assert m.contention
    assert m.idle_cpu_pct == 42.0 and m.idle_power_w == 7.5


def test_without_a_baseline_measure_reports_no_idle_figures():
    m = measure_module.measure(Requests(), SETTINGS, variant="x", warmup_runs=0, repetitions=1, min_duration_s=0.1)
    assert m.idle_cpu_pct is None and m.idle_power_w is None and m.estimate_basis is None


def test_country_average_matches_codecarbons_bundled_data():
    # The value CodeCarbon's tracker uses for Luxembourg (also seen in measured runs)
    assert country_average_g_per_kwh("LUX") == pytest.approx(105.263, rel=1e-3)
    assert country_average_g_per_kwh("usa", "california") > 0
