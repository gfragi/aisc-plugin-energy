"""Results as events for an external monitoring system: one event per variant, linked by a run ID.

The event keeps the common sandbox-results fields (run_id, model, dataset, started_at, ended_at, metrics)
and adds what a reader needs to interpret the numbers: variant, unit, how energy was obtained, where the
carbon intensity came from, and whether the measurement was reliable. Values are plain strings and numbers,
so a collector that flattens the body (`metrics.energy_uj_per_inference`) gets clean attributes.
"""

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .result import EvaluationOutput

logger = logging.getLogger(__name__)

SOURCE = "energy-footprint"
API_KEY_HEADER = "X-Api-Key"
DEFAULT_TIMEOUT_S = 10.0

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


@dataclass
class ExportResult:
    """What happened to each event; never contains the API key."""

    url: str
    results: list[dict[str, Any]] = field(default_factory=list)  # per event: variant, status, error

    @property
    def sent(self) -> int:
        return sum(r["error"] is None for r in self.results)

    @property
    def failed(self) -> int:
        return len(self.results) - self.sent

    @property
    def first_error(self) -> str | None:
        return next((r["error"] for r in self.results if r["error"] is not None), None)


def send_events(
    events: list[dict[str, Any]],
    url: str,
    api_key: str | None,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> ExportResult:
    """POST each event as JSON, with the API key in the X-Api-Key header. Never raises.

    A connection error, a timeout or a 5xx answer is retried once; a 4xx answer is not (the request is wrong
    or not allowed, so retrying wouldn't help). The key is sent only in the header: it is never logged and
    never part of the result.
    """
    import requests

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers[API_KEY_HEADER] = api_key
    result = ExportResult(url=url)
    for event in events:
        status, error = None, None
        for attempt in range(2):
            try:
                response = requests.post(url, data=json.dumps(event), headers=headers, timeout=timeout)
                status = response.status_code
                error = None if response.ok else f"HTTP {status}"
                if response.ok or status < 500:
                    break
            except requests.RequestException as e:
                # The exception names the URL and the failure, not the headers
                status, error = None, f"{type(e).__name__}: {e}"
            if attempt == 0:
                logger.info("Retrying the monitoring export of variant '%s' after: %s", event.get("variant"), error)
        result.results.append({"variant": event.get("variant"), "status": status, "error": error})
    if result.failed:
        logger.warning(
            "Monitoring export to %s: %d of %d events failed (first error: %s)",
            url,
            result.failed,
            len(result.results),
            result.first_error,
        )
    else:
        logger.info("Monitoring export to %s: sent %d events", url, result.sent)
    return result
