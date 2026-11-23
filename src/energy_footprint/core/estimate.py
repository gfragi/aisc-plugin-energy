"""Estimated energy for work that runs somewhere we can't measure, e.g. a remote LLM endpoint.

`estimate()` runs and times the workload exactly like `measure()`, but without a tracker: the energy of
each batch comes from a model of the remote hardware. Results are labelled `estimated-per-<unit>` and
carry the method and its inputs (`estimate_basis`), so they are never mistaken for measurements.

`llm_energy_wh()` implements the EcoLogits LLM inference model
(https://ecologits.ai/latest/methodology/llm_inference/, read 2026-11-23; Rincé & Banse et al.,
JOSS 10, doi:10.21105/joss.07471). Its constants are fitted to the ML.ENERGY leaderboard (vLLM on
NVIDIA H100 80GB). The page gives no uncertainty range, so none is reported here.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .measure import PassRunner, Workload, utc_now
from .result import CONTENTION_THRESHOLD_PCT, MeasurementResult

ESTIMATED_PREFIX = "estimated-per-"

# EcoLogits: GPU energy per output token, f_E(P, B) = alpha * exp(beta * B) * P + gamma, in Wh per token,
# with P the active parameters in billions and B the batch size (fixed at 64)
ENERGY_ALPHA = 1.17e-6
ENERGY_BETA = -1.12e-2
ENERGY_GAMMA = 4.05e-5
BATCH_SIZE = 64
# EcoLogits fallback latency model, f_L(P, B) = alpha * P + beta * B + gamma, in s per output token;
# it bounds the measured request latency, which also contains network and queueing time
LATENCY_ALPHA = 6.78e-4
LATENCY_BETA = 3.12e-4
LATENCY_GAMMA = 1.94e-2
# Server without its GPUs: 1.2 kW for 8 installed GPUs (AWS p5.48xlarge)
SERVER_POWER_W = 1200.0
SERVER_GPUS = 8
# GPU count from model memory: 1.2 x memory overhead, 16-bit weights, 80 GB per GPU
MEMORY_OVERHEAD = 1.2
BITS_PER_WEIGHT = 16
GPU_MEMORY_GB = 80.0
# EcoLogits lists provider PUEs from 1.09 to 1.20; the upper value is used when the data centre is unknown
DEFAULT_ESTIMATE_PUE = 1.2


def gpus_needed(total_params_b: float, bits_per_weight: int = BITS_PER_WEIGHT) -> int:
    """GPUs to hold the model, rounded up to a power of two (1, 2, 4, 8, ...)."""
    memory_gb = MEMORY_OVERHEAD * total_params_b * bits_per_weight / 8
    return 2 ** math.ceil(math.log2(max(math.ceil(memory_gb / GPU_MEMORY_GB), 1)))


def gpu_wh_per_token(active_params_b: float) -> float:
    return ENERGY_ALPHA * math.exp(ENERGY_BETA * BATCH_SIZE) * active_params_b + ENERGY_GAMMA


def generation_latency_s(active_params_b: float, output_tokens: int, request_latency_s: float) -> float:
    per_token = LATENCY_ALPHA * active_params_b + LATENCY_BETA * BATCH_SIZE + LATENCY_GAMMA
    return min(output_tokens * per_token, request_latency_s)


def llm_energy_wh(
    active_params_b: float,
    output_tokens: int,
    request_latency_s: float,
    *,
    total_params_b: float | None = None,
    pue: float = DEFAULT_ESTIMATE_PUE,
) -> float:
    """Estimated energy of one LLM request, in Wh, following EcoLogits.

    E = PUE x (server energy over the generation time + GPUs x GPU energy for the output tokens).
    The server's share is split over its installed GPUs and the batch.
    """
    total = total_params_b if total_params_b is not None else active_params_b
    gpus = gpus_needed(total)
    latency_s = generation_latency_s(active_params_b, output_tokens, request_latency_s)
    server_wh = latency_s / 3600 * SERVER_POWER_W * gpus / SERVER_GPUS / BATCH_SIZE
    gpu_wh = output_tokens * gpu_wh_per_token(active_params_b)
    return pue * (server_wh + gpus * gpu_wh)


@dataclass(frozen=True, slots=True)
class PerUnitEnergy:
    """A fixed energy per unit, e.g. a user's "Wh per 1000 tokens"."""

    wh_per_unit: float

    def __call__(self, units: int, latency_s: float) -> float:
        return units * self.wh_per_unit


def estimate(
    workload: Workload,
    *,
    variant: str,
    energy_wh: Callable[[int, float], float],
    intensity_g_per_kwh: float,
    basis: dict[str, Any],
    warmup_runs: int = 1,
    repetitions: int = 1,
    min_duration_s: float = 0.0,
    contention_threshold_pct: float = CONTENTION_THRESHOLD_PCT,
    on_pass: Callable[[int, float], None] | None = None,
) -> MeasurementResult:
    """Run and time a workload like measure(), with each batch's energy from `energy_wh(units, latency_s)`.

    Nothing is measured locally: CPU, RAM and GPU shares are 0, background load is not judged (the work
    runs elsewhere), and the mode is `estimated-per-<unit>`. `basis` (method and inputs) is kept with
    the result for the report.
    """
    total_wh = 0.0

    def on_batch(units: int, latency_s: float) -> None:
        nonlocal total_wh
        total_wh += energy_wh(units, latency_s)

    runner = PassRunner(workload, on_batch=on_batch)
    runner.warm_up(warmup_runs)
    started_at = utc_now()
    runner.run_until(repetitions, min_duration_s, on_pass)
    ended_at = utc_now()
    if on_pass is not None:
        on_pass(runner.passes, runner.elapsed)

    energy_kwh = total_wh / 1000
    return MeasurementResult(
        variant=variant,
        passes=runner.passes,
        rows=runner.units // runner.passes if runner.passes else 0,
        duration_s=runner.elapsed,
        energy_kwh=energy_kwh,
        cpu_energy_kwh=0.0,
        ram_energy_kwh=0.0,
        gpu_energy_kwh=0.0,
        emissions_kg=energy_kwh * intensity_g_per_kwh / 1000,
        cpu_utilization_pct=0.0,
        measurement_mode=f"{ESTIMATED_PREFIX}{workload.unit}",
        gpu_tracked=False,
        background_cpu_pct=0.0,
        contention_threshold_pct=contention_threshold_pct,
        batch_latencies_s=runner.latencies,
        units=runner.units,
        latency_count=runner.latency_count,
        latency_sum_s=runner.latency_sum,
        started_at=started_at,
        ended_at=ended_at,
        unit=workload.unit,
        estimate_basis=dict(basis),
    )
