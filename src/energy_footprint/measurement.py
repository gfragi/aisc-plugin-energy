"""ONNX inference as a workload for the core measurement; re-exports the core names used here before.

`OnnxWorkload` and `measure_inference` move to the ONNX adapter in step 2 of the core extraction.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from .core.measure import (
    CPU_MODE_LABELS,
    PROGRESS_INTERVAL_S,
    RAPL_ENERGY_FILES,
    TrackerSettings,
    Workload,
    background_cpu_pct,
    create_tracker,
    detect_measurement_mode,
    measure,
    rapl_readable,
)
from .core.result import CONTENTION_THRESHOLD_PCT, KG_TO_NG, KWH_TO_UJ, MeasurementResult
from .onnx_feeds import Feeds, batch_slices, slice_feeds

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

__all__ = [
    "CONTENTION_THRESHOLD_PCT",
    "CPU_MODE_LABELS",
    "KG_TO_NG",
    "KWH_TO_UJ",
    "PROGRESS_INTERVAL_S",
    "RAPL_ENERGY_FILES",
    "MeasurementResult",
    "OnnxWorkload",
    "TrackerSettings",
    "Workload",
    "background_cpu_pct",
    "create_tracker",
    "detect_measurement_mode",
    "measure",
    "measure_inference",
    "rapl_readable",
]


class OnnxWorkload:
    """Runs an ONNX session over the dataset's rows, in batches; one unit = one predicted row."""

    unit = "inference"

    def __init__(self, session: "InferenceSession", feeds: Feeds, n_rows: int, batch_size: int = 0):
        self.session = session
        self.feeds = feeds
        self.n_rows = n_rows
        self.batch_size = batch_size
        self._output_names = [session.get_outputs()[0].name]

    def prepare(self) -> None:
        pass

    def batches(self) -> list[tuple[Feeds, int]]:
        return [
            (slice_feeds(self.feeds, rows), rows.stop - rows.start)
            for rows in batch_slices(self.n_rows, self.batch_size)
        ]

    def run(self, batch: tuple[Feeds, int]) -> int:
        feeds, rows = batch
        self.session.run(self._output_names, feeds)
        return rows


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
    """Run repeated inference passes over the dataset while CodeCarbon tracks energy."""
    return measure(
        OnnxWorkload(session, feeds, n_rows, batch_size),
        settings,
        variant=variant,
        warmup_runs=warmup_runs,
        repetitions=repetitions,
        min_duration_s=min_duration_s,
        contention_threshold_pct=contention_threshold_pct,
        on_pass=on_pass,
    )
