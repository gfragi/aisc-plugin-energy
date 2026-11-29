"""Measuring a set of variants one after another: build, measure, score quality."""

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .measure import idle_baseline, measure
from .quality import QualityMetric, quality_result
from .result import CONTENTION_THRESHOLD_PCT, VariantOutput

if TYPE_CHECKING:
    from .measure import TrackerSettings, Variant

logger = logging.getLogger(__name__)


@dataclass
class Comparison:
    """Variants to compare and the quality metrics to score them with; the first metric is the primary one."""

    variants: Sequence["Variant"]
    quality: Sequence[QualityMetric] = field(default_factory=tuple)


def measure_variants(
    variants: Iterable["Variant"],
    settings: "TrackerSettings",
    *,
    warmup_runs: int = 3,
    repetitions: int = 10,
    min_duration_s: float = 5.0,
    contention_threshold_pct: float = CONTENTION_THRESHOLD_PCT,
    on_pass: Callable[[int, str, int, float], None] | None = None,
    quality: Sequence[QualityMetric] = (),
    on_measured: Callable[[int, VariantOutput], None] | None = None,
    idle_baseline_s: float = 0.0,
) -> list[VariantOutput]:
    """Measure each variant in turn, then score it with every quality metric (the first is the primary one).

    `build()` runs before the tracker starts and the metrics after it stops, so neither is measured. A metric
    that fails is logged and left out of that variant's results.
    Callbacks: `on_pass(index, variant name, passes, elapsed seconds)` during measurement, at most every
    0.5 s; `on_measured(index, output)` once each variant is done.
    `idle_baseline_s`: when > 0, the idle machine is read for this long before the first variant, and its power
    is subtracted from every variant's energy (gross energy is kept beside it). Use with `tracking_mode="machine"`,
    so gross and idle are read over the same boundary.
    """
    idle = idle_baseline(settings, idle_baseline_s) if idle_baseline_s > 0 else None
    if idle is not None:
        logger.info(
            "Idle baseline: %.1f W over %.1f s (%.0f%% CPU)", idle.power_w, idle.duration_s, idle.machine_cpu_pct
        )
    outputs = []
    for index, variant in enumerate(variants):
        workload = variant.build()

        def pass_progress(passes: int, elapsed: float, index: int = index, name: str = variant.name) -> None:
            on_pass(index, name, passes, elapsed)

        measurement = measure(
            workload,
            settings,
            variant=variant.name,
            warmup_runs=warmup_runs,
            repetitions=repetitions,
            min_duration_s=min_duration_s,
            contention_threshold_pct=contention_threshold_pct,
            on_pass=pass_progress if on_pass is not None else None,
            idle=idle,
        )
        qualities = []
        for metric in quality:
            try:
                qualities.append(quality_result(metric, workload))
            except Exception:
                logger.exception("Quality metric '%s' failed for variant '%s'", metric.name, variant.name)
        output = VariantOutput(measurement, qualities=qualities)
        if on_measured is not None:
            on_measured(index, output)
        outputs.append(output)
    return outputs
