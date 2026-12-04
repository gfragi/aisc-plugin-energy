"""Results of a measurement, and the outputs of an evaluation that compares variants."""

import statistics
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from .carbon import ResolvedIntensity
from .quality import QualityResult

if TYPE_CHECKING:
    from .measure import TrackerSettings

KWH_TO_UJ = 3.6e12  # 1 kWh = 3.6 MJ
KG_TO_NG = 1e12
# Default: other work using more than this share of the machine's CPU capacity skews energy and latency
CONTENTION_THRESHOLD_PCT = 10.0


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
    # Functional units done (inferences for ONNX); None = passes x rows. Not part of the reports.
    units: int | None = None
    unit: str = "inference"
    # Exact batch count and total time. batch_latencies_s holds at most MAX_STORED_LATENCIES of them
    # (a fixed-seed random sample past that), so very fast workloads don't produce huge reports.
    # None = every latency is stored. Not part of the reports.
    latency_count: int | None = None
    latency_sum_s: float | None = None
    # When the measured window started and ended (UTC, ISO 8601). Not part of the reports.
    started_at: str | None = None
    ended_at: str | None = None
    # Idle machine before measuring (see core.measure.idle_baseline): its CPU use, when the work ran in another
    # process (not part of the reports), and its power, whenever it was read (None otherwise).
    idle_cpu_pct: float | None = None
    idle_power_w: float | None = None
    # How an estimated (not measured) energy was obtained: method and inputs (see core.estimate).
    # Not part of the reports.
    estimate_basis: dict[str, Any] | None = None
    # What CodeCarbon read, idle included, when an idle baseline was subtracted (see core.measure.measure).
    # energy_kwh, the component energies and emissions_kg are then above idle. None = no idle read: gross is
    # the reported energy itself.
    gross_energy_kwh: float | None = None
    gross_emissions_kg: float | None = None
    # The idle reading's CPU power was as high as the run's own, so the energy above idle can't be told apart
    # from noise (it floored to 0). Usually other work ran during the idle read. Not part of the reports.
    idle_reached_run: bool = False

    @property
    def gross_kwh(self) -> float:
        """Energy with the idle machine included; equals energy_kwh when no idle baseline was subtracted."""
        return self.gross_energy_kwh if self.gross_energy_kwh is not None else self.energy_kwh

    @property
    def gross_kg(self) -> float:
        return self.gross_emissions_kg if self.gross_emissions_kg is not None else self.emissions_kg

    @property
    def idle_energy_kwh(self) -> float:
        """The part of the gross energy that the idle machine would have used anyway."""
        return max(self.gross_kwh - self.energy_kwh, 0.0)

    @property
    def gross_energy_uj_per_inference(self) -> float:
        return self.gross_kwh * KWH_TO_UJ / self.inferences if self.inferences else 0.0

    @property
    def busy_background(self) -> bool:
        """Whether other work competed for the CPU during measurement (e.g. other plugins in the evaluation)."""
        return self.background_cpu_pct > self.contention_threshold_pct

    @property
    def contention(self) -> bool:
        """Whether the energy figures are unreliable: other work competed for the CPU, or the idle reading was as
        high as the run's (see idle_reached_run). Both mean other load skewed the numbers."""
        return self.busy_background or self.idle_reached_run

    @property
    def inferences(self) -> int:
        """Functional units done; the name stays "inferences" because it is part of the AISC reports."""
        return self.units if self.units is not None else self.passes * self.rows

    @property
    def energy_uj_per_inference(self) -> float:
        return self.energy_kwh * KWH_TO_UJ / self.inferences if self.inferences else 0.0

    @property
    def emissions_ng_per_inference(self) -> float:
        return self.emissions_kg * KG_TO_NG / self.inferences if self.inferences else 0.0

    @property
    def average_power_w(self) -> float:
        """Gross: the mean power draw, idle included."""
        return self.gross_kwh * 3_600_000 / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def carbon_intensity_g_per_kwh(self) -> float:
        # From the gross figures, which are never 0 when anything ran (above idle can be)
        return self.gross_kg * 1000 / self.gross_kwh if self.gross_kwh > 0 else 0.0

    @property
    def latencies_sampled(self) -> bool:
        """Whether batch_latencies_s is a sample rather than every batch."""
        return self.latency_count is not None and self.latency_count > len(self.batch_latencies_s)

    @property
    def mean_latency_ms(self) -> float:
        if self.latencies_sampled:
            return self.latency_sum_s / self.latency_count * 1000
        return statistics.fmean(self.batch_latencies_s) * 1000 if self.batch_latencies_s else 0.0

    @property
    def p95_latency_ms(self) -> float:
        """Exact when every latency is stored, estimated from the sample otherwise."""
        if not self.batch_latencies_s:
            return 0.0
        if len(self.batch_latencies_s) == 1:
            return self.batch_latencies_s[0] * 1000
        return statistics.quantiles(self.batch_latencies_s, n=20, method="inclusive")[-1] * 1000

    @property
    def throughput(self) -> float:
        busy = self.latency_sum_s if self.latencies_sampled else sum(self.batch_latencies_s)
        return self.inferences / busy if busy > 0 else 0.0

    def summary(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("batch_latencies_s")
        # Kept out of the reports, whose keys are part of the AISC contract
        data.pop("units")
        data.pop("unit")
        data.pop("latency_count")
        data.pop("latency_sum_s")
        data.pop("started_at")
        data.pop("ended_at")
        data.pop("idle_cpu_pct")
        data.pop("estimate_basis")
        data.pop("idle_reached_run")
        data.update(
            gross_energy_kwh=self.gross_kwh,
            gross_emissions_kg=self.gross_kg,
            gross_energy_uj_per_inference=self.gross_energy_uj_per_inference,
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


@dataclass(slots=True, init=False)
class VariantOutput:
    """One variant's measurement and its quality results; the first quality result is the primary one."""

    measurement: MeasurementResult
    qualities: list[QualityResult]
    # Counts an adapter reports beyond the measurement, e.g. {"requests": 20, "input_tokens": 312} for an LLM.
    # Plain numbers and strings; added to the reports only when there are any.
    details: dict[str, Any]

    def __init__(
        self,
        measurement: MeasurementResult,
        quality: QualityResult | None = None,
        *,
        qualities: list[QualityResult] | None = None,
        details: dict[str, Any] | None = None,
    ):
        self.measurement = measurement
        self.details = dict(details or {})
        if qualities is not None:
            self.qualities = list(qualities)
        else:
            self.qualities = [quality] if quality is not None else []

    @property
    def quality(self) -> QualityResult | None:
        """The primary quality result: it fills the reports' quality fields and drives the verdicts."""
        return self.qualities[0] if self.qualities else None


@dataclass(slots=True)
class EvaluationOutput:
    intensity: ResolvedIntensity
    variants: list[VariantOutput] = field(default_factory=list)
    # The run's settings, read by attribute in the reports (the AISC ConfigForm, or similar)
    config: Any = None
    settings: "TrackerSettings | None" = None
    # One line about sending the results to a monitoring system, when that was done
    export_note: str | None = None
    # Settings that were ignored because their value can't be right (shown in the report)
    notes: list[str] = field(default_factory=list)
