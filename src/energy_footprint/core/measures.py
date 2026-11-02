"""The measures a run reports, as plain rows: the AISC plugin turns them into AISC Measures, the CLI writes
them to measures.json. Names, units, directions and dimensions are part of the AISC contract.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .result import EvaluationOutput, MeasurementResult

# Directions, with the values of AISC's MetricDirection
HIGHER, LOWER, NEUTRAL = "higher", "lower", "neutral"

# Metric name -> (unit, direction, description).
# Units are chosen so typical values land between ~0.1 and 1000: the AISC table rounds to three
# decimals and chart axes truncate long labels. Percentages use "percent", because the AISC KPI card
# treats "%" scores <= 1 as fractions and would show -25.3 as -2530%.
METRICS: dict[str, tuple[str, str, str]] = {
    "Energy Consumed": ("Wh", LOWER, "Total energy over all measured passes"),
    "Energy per Inference": ("µJ", LOWER, "Energy per predicted row"),
    "CPU Energy": ("Wh", LOWER, "CPU share of the total energy"),
    "RAM Energy": ("Wh", LOWER, "RAM share of the total energy (estimated from RAM size)"),
    "GPU Energy": ("Wh", LOWER, "GPU share of the total energy"),
    "CO2 Emissions": ("mg CO2eq", LOWER, "Total emissions over all measured passes"),
    "Emissions per Inference": ("ng CO2eq", LOWER, "Emissions per predicted row"),
    "Mean Latency": ("ms", LOWER, "Mean latency per batch"),
    "P95 Latency": ("ms", LOWER, "95th percentile latency per batch"),
    "Throughput": ("rows/s", HIGHER, "Predicted rows per second of inference time"),
    "Average Power": ("W", LOWER, "Mean power draw during measurement"),
    "CPU Utilization": (
        "percent",
        NEUTRAL,
        "Share of the machine's CPU capacity used by the inference",
    ),
    "Background CPU Load": (
        "percent",
        LOWER,
        "Share of the machine's CPU capacity used by other work during measurement",
    ),
    "Carbon Intensity": ("g CO2eq/kWh", NEUTRAL, "Grid carbon intensity used for emissions"),
    "Model Quality": ("", HIGHER, "Accuracy (classification) or R² (regression)"),
    "Energy Savings vs FP32": ("percent", HIGHER, "Energy per inference saved by INT8"),
    "Quality Delta vs FP32": ("", HIGHER, "INT8 quality minus FP32 quality"),
    # Deliberately a 0-1 fraction with unit "%": the AISC KPI card then shows it as a percentage and
    # colours it green (all reliable), amber or red, so users notice unreliable runs at a glance.
    "Reliable Measurements": (
        "%",
        HIGHER,
        "Share of variants measured while other work stayed under the contention threshold",
    ),
}

# Metrics skewed when other work competes for the CPU; they get an error when a variant was contended
CONTENTION_SENSITIVE = {
    "Energy Consumed",
    "Energy per Inference",
    "CPU Energy",
    "RAM Energy",
    "GPU Energy",
    "CO2 Emissions",
    "Emissions per Inference",
    "Mean Latency",
    "P95 Latency",
    "Throughput",
    "Average Power",
    "Energy Savings vs FP32",
}


def contention_error(*measurements: "MeasurementResult") -> str | None:
    """Error text for metrics computed from contended measurements, or None when all are reliable."""
    contended = [m for m in measurements if m.contention]
    if not contended:
        return None
    worst = max(contended, key=lambda m: m.background_cpu_pct)
    return (
        f"Unreliable: other work used {worst.background_cpu_pct:.0f}% of the machine's CPU while measuring "
        f"{worst.variant} (threshold {worst.contention_threshold_pct:.0f}%). "
        "Re-run when no other evaluation or plugin is running."
    )


def measure_rows(output: "EvaluationOutput", *, quality_name: str | None = None) -> list[dict[str, Any]]:
    """Every measure of a run as a dict with name, score, unit, direction, description, error, dimensions.

    `quality_name`: report only the primary quality metric, under this name and with the metric's name as the
    description (the AISC plugin uses "Model Quality"). None reports every quality metric under its own name.
    """
    rows: list[dict[str, Any]] = []

    def add(
        name: str,
        score: float,
        variant: str,
        m: "MeasurementResult",
        description: str | None = None,
        error: str | None = None,
        *,
        spec: tuple[str, str, str] | None = None,
    ) -> None:
        unit, direction, default_description = spec or METRICS[name]
        if error is None and name in CONTENTION_SENSITIVE:
            error = contention_error(m)
        rows.append(
            {
                "name": name,
                "score": float(score),
                "unit": unit or None,
                "direction": direction,
                "description": description or default_description,
                "error": error,
                "dimensions": {
                    "variant": variant,
                    "measurement_mode": m.measurement_mode,
                    "intensity_source": output.intensity.source.value,
                    "contention": m.contention,
                },
            }
        )

    for v in output.variants:
        m = v.measurement
        add("Energy Consumed", m.energy_kwh * 1000, m.variant, m)
        add("Energy per Inference", m.energy_uj_per_inference, m.variant, m)
        add("CPU Energy", m.cpu_energy_kwh * 1000, m.variant, m)
        add("RAM Energy", m.ram_energy_kwh * 1000, m.variant, m)
        if m.gpu_tracked:
            add("GPU Energy", m.gpu_energy_kwh * 1000, m.variant, m)
        add("CO2 Emissions", m.emissions_kg * 1e6, m.variant, m)
        add("Emissions per Inference", m.emissions_ng_per_inference, m.variant, m)
        add("Mean Latency", m.mean_latency_ms, m.variant, m)
        add("P95 Latency", m.p95_latency_ms, m.variant, m)
        add("Throughput", m.throughput, m.variant, m)
        add("Average Power", m.average_power_w, m.variant, m)
        add("CPU Utilization", m.cpu_utilization_pct, m.variant, m)
        add("Background CPU Load", m.background_cpu_pct, m.variant, m)
        add("Carbon Intensity", m.carbon_intensity_g_per_kwh, m.variant, m)
        if quality_name is not None:
            if v.quality is not None:
                add(quality_name, v.quality.score, m.variant, m, description=v.quality.metric)
        else:
            for q in v.qualities:
                direction = HIGHER if q.higher_is_better else LOWER
                spec = ("", direction, f"Quality metric, {direction} is better")
                add(q.metric, q.score, m.variant, m, spec=spec)

    baseline = next((v for v in output.variants if v.measurement.variant == "fp32"), None)
    for v in output.variants:
        if baseline is None or v is baseline:
            continue
        m, base = v.measurement, baseline.measurement
        if base.energy_uj_per_inference > 0:
            savings = (base.energy_uj_per_inference - m.energy_uj_per_inference) / base.energy_uj_per_inference * 100
            add("Energy Savings vs FP32", savings, m.variant, m, error=contention_error(base, m))
        if v.quality is not None and baseline.quality is not None:
            unit, direction, description = METRICS["Quality Delta vs FP32"]
            # For an error-rate metric, a smaller delta is better
            spec = (unit, direction if v.quality.higher_is_better else LOWER, description)
            add(
                "Quality Delta vs FP32",
                v.quality.score - baseline.quality.score,
                m.variant,
                m,
                description=v.quality.metric,
                spec=spec,
            )

    measurements = [v.measurement for v in output.variants]
    if measurements:
        reliable = sum(not m.contention for m in measurements) / len(measurements)
        worst = max(measurements, key=lambda m: m.background_cpu_pct)
        rows.append(
            {
                "name": "Reliable Measurements",
                "score": reliable,
                "unit": METRICS["Reliable Measurements"][0],
                "direction": METRICS["Reliable Measurements"][1],
                "description": (
                    f"{sum(not m.contention for m in measurements)} of {len(measurements)} variants measured "
                    f"with background CPU load under {worst.contention_threshold_pct:.0f}% "
                    f"(highest: {worst.background_cpu_pct:.0f}% during {worst.variant})"
                ),
                "error": None,
                # No variant: it summarises all variants, and a single row makes it a KPI card in AISC
                "dimensions": {
                    "intensity_source": output.intensity.source.value,
                    "contention": reliable < 1,
                },
            }
        )
    return rows
