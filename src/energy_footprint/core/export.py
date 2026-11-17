"""Results as events for an external monitoring system: one event per variant, linked by a run ID.

The event keeps the common sandbox-results fields (run_id, model, dataset, started_at, ended_at, metrics)
and adds what a reader needs to interpret the numbers: variant, unit, how energy was obtained, where the
carbon intensity came from, and whether the measurement was reliable. Values are plain strings and numbers,
so a collector that flattens the body (`metrics.energy_uj_per_inference`) gets clean attributes.
"""

import hashlib
import re
import unicodedata
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .result import EvaluationOutput

SOURCE = "energy-footprint"

# Per-variant figures sent as metrics, by their report (CSV) names
METRIC_KEYS = (
    "energy_uj_per_inference",
    "emissions_ng_per_inference",
    "energy_kwh",
    "emissions_kg",
    "mean_latency_ms",
    "p95_latency_ms",
    "throughput",
    "average_power_w",
    "cpu_utilization_pct",
    "background_cpu_pct",
    "carbon_intensity_g_per_kwh",
)


def slug(name: str) -> str:
    """A metric name as a plain key: 'Accuracy' -> 'accuracy', 'R²' -> 'r2', 'FNMR@FMR=1e-4' -> 'fnmr_fmr_1e_4'."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_") or "metric"


def fingerprint(kind: str, content: bytes, length: int = 8) -> str:
    """A short, stable name for content without one, e.g. 'onnx:3f9a2c1b'."""
    return f"{kind}:{hashlib.sha256(content).hexdigest()[:length]}"


def build_events(
    output: "EvaluationOutput",
    *,
    run_id: str,
    model: str,
    dataset: str,
    version: str,
    source: str = SOURCE,
) -> list[dict[str, Any]]:
    """One event per variant. started_at / ended_at span the whole run, the same on every event."""
    measurements = [v.measurement for v in output.variants]
    starts = [m.started_at for m in measurements if m.started_at]
    ends = [m.ended_at for m in measurements if m.ended_at]
    baseline = next((m for m in measurements if m.variant == "fp32"), None)

    events = []
    for v in output.variants:
        m = v.measurement
        summary = m.summary()
        metrics: dict[str, Any] = {key: float(summary[key]) for key in METRIC_KEYS}
        for q in v.qualities:
            key = slug(q.metric)
            metrics[f"quality_{key}" if key in metrics else key] = float(q.score)
        if baseline is not None and m is not baseline and baseline.energy_uj_per_inference > 0:
            saved = baseline.energy_uj_per_inference - m.energy_uj_per_inference
            metrics["energy_savings_vs_fp32_pct"] = saved / baseline.energy_uj_per_inference * 100
        events.append(
            {
                "run_id": run_id,
                "source": source,
                "source_version": version,
                "model": model,
                "dataset": dataset,
                "variant": m.variant,
                "started_at": min(starts) if starts else None,
                "ended_at": max(ends) if ends else None,
                "measurement_mode": m.measurement_mode,
                "intensity_source": output.intensity.source.value,
                "reliable": not m.contention,
                "unit": m.unit,
                "metrics": metrics,
            }
        )
    return events
