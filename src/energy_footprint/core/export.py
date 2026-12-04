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
    "gross_energy_kwh",
    "gross_energy_uj_per_inference",
    "emissions_kg",
    "mean_latency_ms",
    "p95_latency_ms",
    "throughput",
    "average_power_w",
    "cpu_utilization_pct",
    "background_cpu_pct",
    "carbon_intensity_g_per_kwh",
)
# Per-unit runs (unit other than "inference", e.g. LLM tokens or requests) are sent in their own units, named
# after the unit: energy_j_per_token, emissions_ug_per_token, tokens_per_s, mean_latency_s, ...
DETAIL_KEYS = ("requests", "input_tokens", "output_tokens")


def _per_unit_metrics(v: Any) -> dict[str, float]:
    m = v.measurement
    unit = m.unit
    units = unit + ("es" if unit.endswith(("s", "x", "ch", "sh")) else "s")
    metrics = {
        f"energy_j_per_{unit}": m.energy_kwh * 3_600_000 / m.inferences if m.inferences else 0.0,
        f"emissions_ug_per_{unit}": m.emissions_kg * 1e9 / m.inferences if m.inferences else 0.0,
        "energy_kwh": m.energy_kwh,
        "emissions_kg": m.emissions_kg,
        "mean_latency_s": m.mean_latency_ms / 1000,
        "p95_latency_s": m.p95_latency_ms / 1000,
        f"{units}_per_s": m.throughput,
        "carbon_intensity_g_per_kwh": m.carbon_intensity_g_per_kwh,
    }
    if m.estimate_basis is None:
        metrics.update(
            average_power_w=m.average_power_w,
            background_cpu_pct=m.background_cpu_pct,
            gross_energy_kwh=m.gross_kwh,
            **{f"gross_energy_j_per_{unit}": m.gross_kwh * 3_600_000 / m.inferences if m.inferences else 0.0},
        )
        if m.idle_power_w is not None:
            metrics["idle_power_w"] = m.idle_power_w
    for key in DETAIL_KEYS:
        if isinstance(v.details.get(key), int | float):
            metrics[key] = v.details[key]
    return {k: float(val) for k, val in metrics.items()}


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
    """One event per variant. started_at / ended_at are that variant's own measured window, so a reader can
    match it with other energy readings of the same time (e.g. the host's monitoring)."""
    measurements = [v.measurement for v in output.variants]
    baseline = next((m for m in measurements if m.variant == "fp32"), None)

    events = []
    for v in output.variants:
        m = v.measurement
        if m.unit == "inference":
            summary = m.summary()
            metrics: dict[str, Any] = {key: float(summary[key]) for key in METRIC_KEYS}
            if m.idle_power_w is not None:
                metrics["idle_power_w"] = float(m.idle_power_w)
        else:
            metrics = _per_unit_metrics(v)
        for q in v.qualities:
            key = slug(q.metric)
            metrics[f"quality_{key}" if key in metrics else key] = float(q.score)
        if (
            baseline is not None
            and m is not baseline
            and baseline.energy_uj_per_inference > 0
            and m.unit == "inference"
        ):
            saved = baseline.energy_uj_per_inference - m.energy_uj_per_inference
            metrics["energy_savings_vs_fp32_pct"] = saved / baseline.energy_uj_per_inference * 100
        event = {
            "run_id": run_id,
            "source": source,
            "source_version": version,
            "model": model,
            "dataset": dataset,
            "variant": m.variant,
            "started_at": m.started_at,
            "ended_at": m.ended_at,
            "measurement_mode": m.measurement_mode,
            "intensity_source": output.intensity.source.value,
            "reliable": not m.contention,
            "unit": m.unit,
            "metrics": metrics,
        }
        if m.estimate_basis is not None:
            # Plain values only, so the collector's flattening gives estimate_basis.method etc.
            event["estimate_basis"] = {
                k: val for k, val in m.estimate_basis.items() if isinstance(val, str | int | float | bool)
            }
        events.append(event)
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
