"""Energy measurement of ONNX inference with CodeCarbon."""

import glob
import logging
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from .onnx_feeds import Feeds, batch_slices, slice_feeds

if TYPE_CHECKING:
    from codecarbon import OfflineEmissionsTracker
    from onnxruntime import InferenceSession

logger = logging.getLogger(__name__)

RAPL_ENERGY_FILES = "/sys/class/powercap/intel-rapl*/energy_uj"
PROGRESS_INTERVAL_S = 0.5
KWH_TO_UJ = 3.6e12  # 1 kWh = 3.6 MJ
KG_TO_NG = 1e12
# Default: other work using more than this share of the machine's CPU capacity skews energy and latency
CONTENTION_THRESHOLD_PCT = 10.0

# CodeCarbon CPU backends -> how the reported energy was obtained
CPU_MODE_LABELS = {
    "intel_rapl": "measured-rapl",
    "windows_emi": "measured-windows-emi",
    "intel_power_gadget": "measured-power-gadget",
    "cpu_load": "estimated-tdp",
    "constant": "estimated-tdp",
}


@dataclass(frozen=True, slots=True)
class TrackerSettings:
    country_iso_code: str
    region: str | None = None
    tracking_mode: str = "process"
    pue: float = 1.0
    carbon_intensity_g_per_kwh: float | None = None
    cpu_power_watts: float | None = None
    measure_power_secs: float = 0.5


@dataclass(slots=True)
class MeasurementResult:
    variant: str
    passes: int
    rows: int
    duration_s: float
    energy_kwh: float
    cpu_energy_kwh: float
    ram_energy_kwh: float
    gpu_energy_kwh: float
    emissions_kg: float
    cpu_utilization_pct: float
    measurement_mode: str
    gpu_tracked: bool
    background_cpu_pct: float = 0.0
    contention_threshold_pct: float = CONTENTION_THRESHOLD_PCT
    batch_latencies_s: list[float] = field(default_factory=list, repr=False)
    hardware: dict[str, Any] = field(default_factory=dict)

    @property
    def contention(self) -> bool:
        """Whether other work competed for the CPU during measurement (e.g. other plugins in the evaluation)."""
        return self.background_cpu_pct > self.contention_threshold_pct

    @property
    def inferences(self) -> int:
        return self.passes * self.rows

    @property
    def energy_uj_per_inference(self) -> float:
        return self.energy_kwh * KWH_TO_UJ / self.inferences if self.inferences else 0.0

    @property
    def emissions_ng_per_inference(self) -> float:
        return self.emissions_kg * KG_TO_NG / self.inferences if self.inferences else 0.0

    @property
    def average_power_w(self) -> float:
        return self.energy_kwh * 3_600_000 / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def carbon_intensity_g_per_kwh(self) -> float:
        return self.emissions_kg * 1000 / self.energy_kwh if self.energy_kwh > 0 else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return statistics.fmean(self.batch_latencies_s) * 1000 if self.batch_latencies_s else 0.0

    @property
    def p95_latency_ms(self) -> float:
        if not self.batch_latencies_s:
            return 0.0
        if len(self.batch_latencies_s) == 1:
            return self.batch_latencies_s[0] * 1000
        return statistics.quantiles(self.batch_latencies_s, n=20, method="inclusive")[-1] * 1000

    @property
    def throughput(self) -> float:
        busy = sum(self.batch_latencies_s)
        return self.inferences / busy if busy > 0 else 0.0

    def summary(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("batch_latencies_s")
        data.update(
            inferences=self.inferences,
            energy_uj_per_inference=self.energy_uj_per_inference,
            emissions_ng_per_inference=self.emissions_ng_per_inference,
            average_power_w=self.average_power_w,
            carbon_intensity_g_per_kwh=self.carbon_intensity_g_per_kwh,
            mean_latency_ms=self.mean_latency_ms,
            p95_latency_ms=self.p95_latency_ms,
            throughput=self.throughput,
            contention=self.contention,
        )
        return data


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


def measure_inference(
    variant: str,
    session: "InferenceSession",
    feeds: Feeds,
    n_rows: int,
    settings: TrackerSettings,
    *,
    batch_size: int = 0,
    warmup_runs: int = 3,
    repetitions: int = 10,
    min_duration_s: float = 5.0,
    contention_threshold_pct: float = CONTENTION_THRESHOLD_PCT,
    on_pass: Callable[[int, float], None] | None = None,
) -> MeasurementResult:
    """Run repeated inference passes over the dataset while CodeCarbon tracks energy.

    Warm-up passes run outside the tracker. Passes are repeated until both
    `repetitions` and `min_duration_s` are reached, because runs much shorter
    than CodeCarbon's sampling interval give unreliable readings.
    """
    output_names = [session.get_outputs()[0].name]
    batches = [slice_feeds(feeds, rows) for rows in batch_slices(n_rows, batch_size)]

    def run_pass(latencies: list[float] | None = None) -> None:
        for batch in batches:
            start = time.perf_counter()
            session.run(output_names, batch)
            if latencies is not None:
                latencies.append(time.perf_counter() - start)

    for _ in range(warmup_runs):
        run_pass()

    import psutil

    tracker = create_tracker(settings)
    process = psutil.Process()
    latencies: list[float] = []
    passes = 0
    tracker.start()
    try:
        cpu_before = process.cpu_times()
        machine_before = _machine_cpu_seconds(psutil.cpu_times())
        started = time.perf_counter()
        elapsed = 0.0
        last_report = -PROGRESS_INTERVAL_S
        while passes < repetitions or elapsed < min_duration_s:
            run_pass(latencies)
            passes += 1
            elapsed = time.perf_counter() - started
            # Fast models do thousands of passes per second; report progress at a bounded rate
            if on_pass is not None and elapsed - last_report >= PROGRESS_INTERVAL_S:
                on_pass(passes, elapsed)
                last_report = elapsed
        cpu_after = process.cpu_times()
        machine_after = _machine_cpu_seconds(psutil.cpu_times())
    finally:
        tracker.stop()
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

    data = tracker.final_emissions_data
    mode, gpu_tracked = detect_measurement_mode(
        tracker, cpu_power_forced=getattr(tracker, "_force_cpu_power", None) is not None
    )
    return MeasurementResult(
        variant=variant,
        passes=passes,
        rows=n_rows,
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
        batch_latencies_s=latencies,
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
