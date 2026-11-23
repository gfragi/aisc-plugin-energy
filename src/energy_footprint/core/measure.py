"""Energy measurement of any workload with CodeCarbon: warm-up, repeated passes, contention check."""

import glob
import logging
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .result import CONTENTION_THRESHOLD_PCT, MeasurementResult

if TYPE_CHECKING:
    from codecarbon import OfflineEmissionsTracker

logger = logging.getLogger(__name__)

RAPL_ENERGY_FILES = "/sys/class/powercap/intel-rapl*/energy_uj"
PROGRESS_INTERVAL_S = 0.5
# Batch latencies kept for the report; past this, a fixed-seed reservoir sample (exact count and sum kept)
MAX_STORED_LATENCIES = 100_000
LATENCY_SAMPLE_SEED = 0
# CodeCarbon CPU backends -> how the reported energy was obtained
CPU_MODE_LABELS = {
    "intel_rapl": "measured-rapl",
    "windows_emi": "measured-windows-emi",
    "intel_power_gadget": "measured-power-gadget",
    "cpu_load": "estimated-tdp",
    "constant": "estimated-tdp",
}


def utc_now() -> str:
    """The current time in UTC as ISO 8601 with a Z suffix, e.g. 2026-11-08T17:00:00.123Z."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@runtime_checkable
class Workload(Protocol):
    """What is measured: one pass runs every batch once."""

    unit: str  # functional unit, e.g. "inference", "enrolment", "search", "token"

    def prepare(self) -> None:
        """Load models, warm caches; not measured."""

    def batches(self) -> Iterable[Any]:
        """The batches of one pass; built once before measuring."""

    def run(self, batch: Any) -> int:
        """Do the work for one batch and return the number of units completed."""


@runtime_checkable
class Variant(Protocol):
    """One of the things being compared, e.g. "fp32" and "int8", or two batch sizes."""

    name: str

    def build(self) -> Workload:
        """Create the workload; runs before measuring, so its cost is not measured."""


@dataclass(frozen=True, slots=True)
class TrackerSettings:
    country_iso_code: str
    region: str | None = None
    tracking_mode: str = "process"
    pue: float = 1.0
    carbon_intensity_g_per_kwh: float | None = None
    cpu_power_watts: float | None = None
    measure_power_secs: float = 0.5


def background_cpu_pct(
    process_cpu_seconds: float,
    machine_busy_seconds: float,
    machine_total_seconds: float,
    elapsed_s: float,
    cpu_count: int,
) -> tuple[float, float]:
    """This process's and other work's share of the machine's CPU capacity (in %) over a time window.

    `machine_*_seconds` are deltas of system-wide CPU times summed over all cores, so
    busy / total is the machine's utilization regardless of core count.
    """
    process_pct = process_cpu_seconds / (elapsed_s * cpu_count) * 100 if elapsed_s > 0 and cpu_count else 0.0
    machine_pct = machine_busy_seconds / machine_total_seconds * 100 if machine_total_seconds > 0 else 0.0
    return process_pct, max(machine_pct - process_pct, 0.0)


def _machine_cpu_seconds(times: Any) -> tuple[float, float]:
    """(busy, total) seconds from psutil.cpu_times(); waiting on I/O counts as idle."""
    total = sum(times)
    idle = times.idle + getattr(times, "iowait", 0.0)
    return total - idle, total


def rapl_readable() -> bool:
    """Whether RAPL energy counters are visible and readable (Linux, powercap mounted, enough permissions)."""
    for path in glob.glob(RAPL_ENERGY_FILES):
        try:
            with open(path) as f:
                f.read()
            return True
        except OSError:
            continue
    return False


def create_tracker(settings: TrackerSettings) -> "OfflineEmissionsTracker":
    from codecarbon import OfflineEmissionsTracker

    # CodeCarbon logs "offline tracker init" and a multiple-runs notice before it applies log_level
    logging.getLogger("codecarbon").setLevel(logging.ERROR)

    kwargs: dict[str, Any] = {
        "project_name": "aisc-energy-footprint",
        "country_iso_code": settings.country_iso_code,
        "tracking_mode": settings.tracking_mode,
        "measure_power_secs": settings.measure_power_secs,
        "pue": settings.pue,
        # Results are reported as measures and artifacts, so CodeCarbon writes no output of its own
        "output_methods": [],
        "log_level": "error",
        "allow_multiple_runs": True,
    }
    if settings.region:
        kwargs["region"] = settings.region
    if settings.carbon_intensity_g_per_kwh is not None:
        kwargs["force_carbon_intensity_g_co2e_kwh"] = settings.carbon_intensity_g_per_kwh
    # CodeCarbon skips hardware meters when a CPU power is forced, so only use it as an estimate fallback
    if settings.cpu_power_watts is not None:
        if rapl_readable():
            logger.info("RAPL is available; ignoring the configured CPU power of %s W", settings.cpu_power_watts)
        else:
            kwargs["force_cpu_power"] = settings.cpu_power_watts

    return OfflineEmissionsTracker(**kwargs)


def detect_measurement_mode(tracker: "OfflineEmissionsTracker", cpu_power_forced: bool) -> tuple[str, bool]:
    """How CodeCarbon obtained CPU energy, and whether a GPU was tracked."""
    from codecarbon.external.hardware import CPU, GPU, AppleSiliconChip

    mode = "estimated-tdp"
    gpu_tracked = False
    for hardware in getattr(tracker, "_hardware", []):
        if isinstance(hardware, AppleSiliconChip):
            mode = "measured-powermetrics"
        elif isinstance(hardware, CPU):
            mode = CPU_MODE_LABELS.get(getattr(hardware, "_mode", ""), "estimated-tdp")
        elif isinstance(hardware, GPU):
            gpu_tracked = True

    if mode == "estimated-tdp" and cpu_power_forced:
        mode = "estimated-user-power"
    return mode, gpu_tracked


@dataclass(frozen=True, slots=True)
class IdleBaseline:
    """The machine with no work of ours running: its CPU use and power over a short window."""

    machine_cpu_pct: float
    power_w: float
    duration_s: float


def idle_baseline(settings: TrackerSettings, seconds: float) -> IdleBaseline:
    """Measure the machine's CPU use and power while this process waits, before the work starts.

    Used when the measured work runs in another process on the same machine (e.g. an LLM server), so the
    usual "machine minus this process" share would count that work as background load.
    """
    import psutil

    tracker = create_tracker(settings)
    tracker.start()
    try:
        before = _machine_cpu_seconds(psutil.cpu_times())
        time.sleep(seconds)
        after = _machine_cpu_seconds(psutil.cpu_times())
    finally:
        tracker.stop()
    data = tracker.final_emissions_data
    total = after[1] - before[1]
    duration = float(data.duration)
    return IdleBaseline(
        machine_cpu_pct=(after[0] - before[0]) / total * 100 if total > 0 else 0.0,
        power_w=float(data.energy_consumed) * 3_600_000 / duration if duration > 0 else 0.0,
        duration_s=duration,
    )


class PassRunner:
    """Runs a workload's passes and times every batch: shared by measure() and core.estimate.

    The workload is prepared and its batches built once, here, so neither is part of a measured window.
    """

    def __init__(self, workload: Workload, on_batch: Callable[[int, float], None] | None = None):
        workload.prepare()
        self.workload = workload
        self.batches = list(workload.batches())
        self.on_batch = on_batch
        self.units = 0
        self.latency_count = 0
        self.latency_sum = 0.0
        self.latencies: list[float] = []
        self.passes = 0
        self.elapsed = 0.0
        self._max_stored = MAX_STORED_LATENCIES
        self._sampler = random.Random(LATENCY_SAMPLE_SEED)

    def run_pass(self, timed: bool = True) -> None:
        latencies = self.latencies
        for batch in self.batches:
            start = time.perf_counter()
            done = self.workload.run(batch)
            if timed:
                latency = time.perf_counter() - start
                self.units += done
                self.latency_count += 1
                self.latency_sum += latency
                if self.latency_count <= self._max_stored:
                    latencies.append(latency)
                else:
                    # Reservoir sampling: every batch has the same chance to be kept
                    slot = self._sampler.randrange(self.latency_count)
                    if slot < self._max_stored:
                        latencies[slot] = latency
                if self.on_batch is not None:
                    self.on_batch(done, latency)

    def warm_up(self, runs: int) -> None:
        for _ in range(runs):
            self.run_pass(timed=False)

    def run_until(
        self,
        repetitions: int,
        min_duration_s: float,
        on_pass: Callable[[int, float], None] | None = None,
    ) -> None:
        """Timed passes until both `repetitions` and `min_duration_s` are reached."""
        started = time.perf_counter()
        last_report = -PROGRESS_INTERVAL_S
        while self.passes < repetitions or self.elapsed < min_duration_s:
            self.run_pass()
            self.passes += 1
            self.elapsed = time.perf_counter() - started
            # Fast models do thousands of passes per second; report progress at a bounded rate
            if on_pass is not None and self.elapsed - last_report >= PROGRESS_INTERVAL_S:
                on_pass(self.passes, self.elapsed)
                last_report = self.elapsed


def measure(
    workload: Workload,
    settings: TrackerSettings,
    *,
    variant: str,
    warmup_runs: int = 3,
    repetitions: int = 10,
    min_duration_s: float = 5.0,
    contention_threshold_pct: float = CONTENTION_THRESHOLD_PCT,
    on_pass: Callable[[int, float], None] | None = None,
    background_from: IdleBaseline | None = None,
) -> MeasurementResult:
    """Run repeated passes of a workload while CodeCarbon tracks energy.

    Warm-up passes run outside the tracker. Passes are repeated until both
    `repetitions` and `min_duration_s` are reached, because runs much shorter
    than CodeCarbon's sampling interval give unreliable readings.

    `background_from`: when the work runs in another process (e.g. an LLM server on this machine), other
    work's load is taken from this idle baseline instead of the machine's use minus this process's.
    """
    runner = PassRunner(workload)
    runner.warm_up(warmup_runs)

    import psutil

    tracker = create_tracker(settings)
    process = psutil.Process()
    started_at = utc_now()
    tracker.start()
    try:
        cpu_before = process.cpu_times()
        machine_before = _machine_cpu_seconds(psutil.cpu_times())
        runner.run_until(repetitions, min_duration_s, on_pass)
        cpu_after = process.cpu_times()
        machine_after = _machine_cpu_seconds(psutil.cpu_times())
    finally:
        tracker.stop()
    ended_at = utc_now()
    passes, elapsed = runner.passes, runner.elapsed
    if on_pass is not None:
        on_pass(passes, elapsed)

    # CodeCarbon reports 0 utilization in process mode, so measure it here, together with
    # the load from other work (e.g. other plugins running in parallel in the same evaluation)
    cpu_utilization_pct, background_pct = background_cpu_pct(
        process_cpu_seconds=(cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system),
        machine_busy_seconds=machine_after[0] - machine_before[0],
        machine_total_seconds=machine_after[1] - machine_before[1],
        elapsed_s=elapsed,
        cpu_count=psutil.cpu_count() or 1,
    )
    if background_from is not None:
        background_pct = background_from.machine_cpu_pct

    data = tracker.final_emissions_data
    mode, gpu_tracked = detect_measurement_mode(
        tracker, cpu_power_forced=getattr(tracker, "_force_cpu_power", None) is not None
    )
    units = runner.units
    return MeasurementResult(
        variant=variant,
        passes=passes,
        # Units per pass; for ONNX the dataset's rows
        rows=units // passes if passes else 0,
        duration_s=float(data.duration),
        energy_kwh=float(data.energy_consumed),
        cpu_energy_kwh=float(data.cpu_energy),
        ram_energy_kwh=float(data.ram_energy),
        gpu_energy_kwh=float(data.gpu_energy),
        emissions_kg=float(data.emissions),
        cpu_utilization_pct=cpu_utilization_pct,
        measurement_mode=mode,
        gpu_tracked=gpu_tracked,
        background_cpu_pct=background_pct,
        contention_threshold_pct=contention_threshold_pct,
        batch_latencies_s=runner.latencies,
        units=units,
        latency_count=runner.latency_count,
        latency_sum_s=runner.latency_sum,
        started_at=started_at,
        ended_at=ended_at,
        unit=workload.unit,
        idle_cpu_pct=background_from.machine_cpu_pct if background_from is not None else None,
        idle_power_w=background_from.power_w if background_from is not None else None,
        hardware={
            "os": data.os,
            "cpu_model": data.cpu_model,
            "cpu_count": data.cpu_count,
            "gpu_model": data.gpu_model,
            "gpu_count": data.gpu_count,
            "ram_total_size_gb": data.ram_total_size,
            "country_iso_code": data.country_iso_code,
            "region": data.region,
            "tracking_mode": data.tracking_mode,
            "pue": data.pue,
            "codecarbon_version": data.codecarbon_version,
        },
    )
