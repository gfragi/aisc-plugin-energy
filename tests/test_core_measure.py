"""core.measure with plain-Python workloads: very fast operations (R4) and the latency cap."""

import importlib
import math
import statistics

import pytest

from energy_footprint.core import EvaluationOutput, ResolvedIntensity, TrackerSettings, VariantOutput, report_json
from energy_footprint.core.carbon import IntensitySource

# `energy_footprint.core.measure` the function hides the module of the same name in attribute access
measure_module = importlib.import_module("energy_footprint.core.measure")
SETTINGS = TrackerSettings(country_iso_code="LUX")


class TinyWorkload:
    """One unit per call, each well under a microsecond of work."""

    unit = "op"

    def prepare(self) -> None:
        self.value = 0

    def batches(self) -> list[int]:
        return [1]

    def run(self, batch: int) -> int:
        self.value += batch
        return 1


class SlowerWorkload(TinyWorkload):
    """A few batches per pass, so the run stays far below the latency cap."""

    def batches(self) -> list[int]:
        return [1, 2, 3]

    def run(self, batch: int) -> int:
        return sum(range(200 * batch)) and 1


def _measure(workload, min_duration_s: float):
    return measure_module.measure(
        workload, SETTINGS, variant="tiny", warmup_runs=0, repetitions=1, min_duration_s=min_duration_s
    )


def test_microsecond_operations_are_measured(tmp_path):
    m = _measure(TinyWorkload(), min_duration_s=0.5)

    assert m.duration_s >= 0.5
    assert m.units >= 100_000
    assert m.unit == "op"
    assert m.latency_count == m.units == m.passes  # one batch of one unit per pass
    assert len(m.batch_latencies_s) <= measure_module.MAX_STORED_LATENCIES
    energy = m.energy_uj_per_inference
    assert math.isfinite(energy) and energy > 0
    assert m.mean_latency_ms == pytest.approx(m.latency_sum_s / m.latency_count * 1000)

    output = EvaluationOutput(ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE), [VariantOutput(m)])
    assert len(report_json(output)) < 5_000_000


def test_latencies_past_the_cap_are_sampled_reproducibly(monkeypatch):
    monkeypatch.setattr(measure_module, "MAX_STORED_LATENCIES", 1_000)
    m = _measure(TinyWorkload(), min_duration_s=0.2)

    assert m.latency_count > 1_000
    assert len(m.batch_latencies_s) == 1_000
    assert m.latencies_sampled
    # Throughput and mean use the exact totals, not the sample
    assert m.throughput == pytest.approx(m.units / m.latency_sum_s)
    assert m.mean_latency_ms == pytest.approx(m.latency_sum_s / m.latency_count * 1000)
    assert m.p95_latency_ms > 0
    assert "latency_count" not in m.summary() and "latency_sum_s" not in m.summary()


def test_below_the_cap_every_latency_is_kept_and_values_are_unchanged():
    m = _measure(SlowerWorkload(), min_duration_s=0.05)

    assert m.latency_count == len(m.batch_latencies_s) == 3 * m.passes
    assert not m.latencies_sampled
    # The same formulas as before the cap existed
    assert m.mean_latency_ms == statistics.fmean(m.batch_latencies_s) * 1000
    assert m.throughput == m.units / sum(m.batch_latencies_s)


class _NamedVariant:
    def __init__(self, name: str):
        self.name = name
        self.built = False

    def build(self) -> SlowerWorkload:
        self.built = True
        return SlowerWorkload()


def test_measure_variants_runs_each_variant_in_order():
    from energy_footprint.core import QualityResult, TaskType, measure_variants

    variants = [_NamedVariant(name) for name in ("a", "b", "c")]
    passes, measured = [], []
    outputs = measure_variants(
        variants,
        SETTINGS,
        warmup_runs=0,
        repetitions=2,
        min_duration_s=0.0,
        on_pass=lambda index, name, n, elapsed: passes.append((index, name)),
        score=lambda workload: QualityResult(TaskType.CLASSIFICATION, "Dummy", 1.0),
        on_measured=lambda index, output: measured.append((index, output.measurement.variant)),
    )

    assert [o.measurement.variant for o in outputs] == ["a", "b", "c"]
    assert all(v.built for v in variants)
    assert measured == [(0, "a"), (1, "b"), (2, "c")]
    assert {name for _, name in passes} == {"a", "b", "c"}
    assert all(o.quality.metric == "Dummy" for o in outputs)
    assert all(o.measurement.passes >= 2 for o in outputs)
