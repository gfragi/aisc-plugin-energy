"""The measures a run reports, as plain rows: the AISC plugin turns them into AISC Measures, the CLI writes
them to measures.json. Names, units, directions and dimensions are part of the AISC contract.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .result import EvaluationOutput, MeasurementResult

# Directions, with the values of AISC's MetricDirection
HIGHER, LOWER, NEUTRAL = "higher", "lower", "neutral"

# What CodeCarbon's energy covers: the CPU package (RAPL counters, or TDP x load) and RAM, always modelled
AVERAGE_POWER_DESCRIPTION = (
    "Mean gross power draw during measurement: CPU package (RAPL, or estimated from TDP; see measurement_mode) "
    "+ RAM (estimated)"
)

# Metric name -> (unit, direction, description).
# Units are chosen so typical values land between ~0.1 and 1000: the AISC table rounds to three
# decimals and chart axes truncate long labels. Percentages use "percent", because the AISC KPI card
# treats "%" scores <= 1 as fractions and would show -25.3 as -2530%.
METRICS: dict[str, tuple[str, str, str]] = {
    "Energy Consumed": ("Wh", LOWER, "Energy above the idle machine over all measured passes"),
    "Energy per Inference": ("µJ", LOWER, "Energy above the idle machine per predicted row"),
    "Gross Energy Consumed": ("Wh", LOWER, "Energy over all measured passes, idle draw included"),
    "Gross Energy per Inference": ("µJ", LOWER, "Energy per predicted row, idle draw included"),
    "CPU Energy": ("Wh", LOWER, "CPU package share of the energy above idle"),
    "RAM Energy": ("Wh", LOWER, "RAM share of the energy above idle (estimated from RAM size, never measured)"),
    "GPU Energy": ("Wh", LOWER, "GPU share of the energy above idle"),
    "CO2 Emissions": ("mg CO2eq", LOWER, "Total emissions over all measured passes"),
    "Emissions per Inference": ("ng CO2eq", LOWER, "Emissions per predicted row"),
    "Mean Latency": ("ms", LOWER, "Mean latency per batch"),
    "P95 Latency": ("ms", LOWER, "95th percentile latency per batch"),
    "Throughput": ("rows/s", HIGHER, "Predicted rows per second of inference time"),
    "Average Power": (
        "W",
        LOWER,
        AVERAGE_POWER_DESCRIPTION,
    ),
    "Idle Baseline Power": ("W", NEUTRAL, "Power draw of the machine before measuring, with no inference running"),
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
    "Gross Energy Consumed",
    "Gross Energy per Inference",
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


def without_idle(description: str, m: "MeasurementResult") -> str:
    """A description for a run with no idle baseline subtracted (or an estimate): its energy is gross."""
    if m.gross_energy_kwh is not None:
        return description
    return description.replace(" above the idle machine", "").replace("the energy above idle", "the total energy")


def idle_reached_text(m: "MeasurementResult") -> str:
    return (
        f"the idle machine drew {m.idle_power_w or 0:.1f} W before measuring, as much as the CPU drew while "
        f"measuring {m.variant}, so the energy above idle can't be told apart from noise. Other work was likely "
        "running during the idle read; re-run when nothing else is running, with a longer Idle Baseline and "
        "Minimum Measurement Time"
    )


def contention_error(*measurements: "MeasurementResult") -> str | None:
    """Error text for metrics computed from contended measurements, or None when all are reliable."""
    contended = [m for m in measurements if m.busy_background]
    if not contended:
        reached = next((m for m in measurements if m.idle_reached_run), None)
        return f"Unreliable: {idle_reached_text(reached)}." if reached is not None else None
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
                "description": without_idle(description or default_description, m),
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
        add("Gross Energy Consumed", m.gross_kwh * 1000, m.variant, m)
        add("Gross Energy per Inference", m.gross_energy_uj_per_inference, m.variant, m)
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
        if m.idle_power_w is not None:
            add("Idle Baseline Power", m.idle_power_w, m.variant, m)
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
        elif base.idle_reached_run:
            # No energy above idle to compare with; still reported, marked unreliable, so the measures don't change
            add("Energy Savings vs FP32", 0.0, m.variant, m, error=contention_error(base, m))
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


# ---- Per-token / per-request runs (e.g. an LLM endpoint) ----

# Per-unit energy in J and emissions in µg CO2eq: an LLM output token takes about 0.1-10 J, a request
# 10-1000 J. Latencies are per request, in seconds.
PER_UNIT_METRICS: dict[str, tuple[str, str, str]] = {
    "Energy Consumed": ("Wh", LOWER, "Energy above the idle machine over all measured requests"),
    "Energy per {Unit}": ("J", LOWER, "Energy above the idle machine per {unit}"),
    "Gross Energy Consumed": ("Wh", LOWER, "Energy over all measured requests, idle draw included"),
    "Gross Energy per {Unit}": ("J", LOWER, "Energy per {unit}, idle draw included"),
    "CO2 Emissions": ("mg CO2eq", LOWER, "Total emissions over all measured requests"),
    "Emissions per {Unit}": ("µg CO2eq", LOWER, "Emissions per {unit}"),
    "Mean Latency": ("s", LOWER, "Mean time per request"),
    "P95 Latency": ("s", LOWER, "95th percentile time per request"),
    "Throughput": ("{units}/s", HIGHER, "{Units} per second of request time"),
    "Requests": ("", NEUTRAL, "Measured requests"),
    "Output Tokens": ("tokens", NEUTRAL, "Tokens generated in the measured requests"),
    "Input Tokens": ("tokens", NEUTRAL, "Prompt tokens sent in the measured requests"),
    "Average Power": (
        "W",
        LOWER,
        AVERAGE_POWER_DESCRIPTION,
    ),
    "Idle Baseline Power": ("W", NEUTRAL, "Power draw of the machine before measuring, with no requests"),
    "Background CPU Load": ("percent", LOWER, "Machine CPU use before measuring, with no requests"),
    "Carbon Intensity": ("g CO2eq/kWh", NEUTRAL, "Grid carbon intensity used for emissions"),
    "Reliable Measurements": (
        "%",
        HIGHER,
        "Share of variants measured while other work stayed under the contention threshold",
    ),
}
PER_UNIT_CONTENTION_SENSITIVE = {
    "Energy Consumed",
    "Energy per {Unit}",
    "Gross Energy Consumed",
    "Gross Energy per {Unit}",
    "CO2 Emissions",
    "Emissions per {Unit}",
    "Mean Latency",
    "P95 Latency",
    "Throughput",
    "Average Power",
}
# Only meaningful when energy was measured on this machine
MEASURED_ONLY = {
    "Gross Energy Consumed",
    "Gross Energy per {Unit}",
    "Average Power",
    "Idle Baseline Power",
    "Background CPU Load",
    "Reliable Measurements",
}
# Detail keys (VariantOutput.details) reported as measures
DETAIL_METRICS = {"requests": "Requests", "output_tokens": "Output Tokens", "input_tokens": "Input Tokens"}


def _plural(unit: str) -> str:
    return unit + ("es" if unit.endswith(("s", "x", "ch", "sh")) else "s")


def _for_unit(text: str, unit: str) -> str:
    return text.format(unit=unit, Unit=unit.capitalize(), units=_plural(unit), Units=_plural(unit).capitalize())


def per_unit_metric_names(unit: str, *, measured: bool) -> list[str]:
    """The measure names of a per-unit run, e.g. "Energy per Token", in table order."""
    return [_for_unit(n, unit) for n in PER_UNIT_METRICS if measured or n not in MEASURED_ONLY]


def is_estimated(m: "MeasurementResult") -> bool:
    return m.estimate_basis is not None


def per_unit_measure_rows(output: "EvaluationOutput") -> list[dict[str, Any]]:
    """The measures of a per-token or per-request run, rows shaped as in measure_rows().

    Estimated runs (core.estimate) say so in each energy and emissions description and leave out what only a
    measurement on this machine has (power, background load, reliability).
    """
    rows: list[dict[str, Any]] = []

    def add(template: str, score: float, m: "MeasurementResult", description: str | None = None) -> None:
        unit_text, direction, default_description = PER_UNIT_METRICS[template]
        error = contention_error(m) if template in PER_UNIT_CONTENTION_SENSITIVE else None
        rows.append(
            {
                "name": _for_unit(template, m.unit),
                "score": float(score),
                "unit": _for_unit(unit_text, m.unit) or None,
                "direction": direction,
                "description": without_idle(description or _for_unit(default_description, m.unit), m),
                "error": error,
                "dimensions": {
                    "variant": m.variant,
                    "measurement_mode": m.measurement_mode,
                    "intensity_source": output.intensity.source.value,
                    "contention": m.contention,
                },
            }
        )

    for v in output.variants:
        m = v.measurement
        estimated = is_estimated(m)
        label = " (estimated, not measured)" if estimated else ""

        def described(template: str, m: "MeasurementResult" = m, label: str = label) -> str:
            return _for_unit(PER_UNIT_METRICS[template][2], m.unit) + label

        per_unit_j = m.energy_kwh * 3_600_000 / m.inferences if m.inferences else 0.0
        per_unit_ug = m.emissions_kg * 1e9 / m.inferences if m.inferences else 0.0
        add("Energy Consumed", m.energy_kwh * 1000, m, described("Energy Consumed"))
        add("Energy per {Unit}", per_unit_j, m, described("Energy per {Unit}"))
        if not estimated:
            add("Gross Energy Consumed", m.gross_kwh * 1000, m)
            add("Gross Energy per {Unit}", m.gross_kwh * 3_600_000 / m.inferences if m.inferences else 0.0, m)
        add("CO2 Emissions", m.emissions_kg * 1e6, m, described("CO2 Emissions"))
        add("Emissions per {Unit}", per_unit_ug, m, described("Emissions per {Unit}"))
        add("Mean Latency", m.mean_latency_ms / 1000, m)
        add("P95 Latency", m.p95_latency_ms / 1000, m)
        add("Throughput", m.throughput, m)
        for key, name in DETAIL_METRICS.items():
            if isinstance(v.details.get(key), int | float):
                add(name, v.details[key], m)
        if not estimated:
            add("Average Power", m.average_power_w, m)
            if m.idle_power_w is not None:
                add("Idle Baseline Power", m.idle_power_w, m)
            add(
                "Background CPU Load",
                m.background_cpu_pct,
                m,
                None if m.idle_cpu_pct is not None else METRICS["Background CPU Load"][2],
            )
        add("Carbon Intensity", m.carbon_intensity_g_per_kwh, m)

    measured = [v.measurement for v in output.variants if not is_estimated(v.measurement)]
    if measured:
        reliable = sum(not m.contention for m in measured) / len(measured)
        worst = max(measured, key=lambda m: m.background_cpu_pct)
        unit_text, direction, _ = PER_UNIT_METRICS["Reliable Measurements"]
        rows.append(
            {
                "name": "Reliable Measurements",
                "score": reliable,
                "unit": unit_text,
                "direction": direction,
                "description": (
                    f"{sum(not m.contention for m in measured)} of {len(measured)} variants measured with "
                    + (
                        f"the machine's idle CPU use under {worst.contention_threshold_pct:.0f}% "
                        f"(highest: {worst.background_cpu_pct:.0f}% before {worst.variant})"
                        if worst.idle_cpu_pct is not None
                        else f"background CPU load under {worst.contention_threshold_pct:.0f}% "
                        f"(highest: {worst.background_cpu_pct:.0f}% during {worst.variant})"
                    )
                ),
                "error": None,
                "dimensions": {"intensity_source": output.intensity.source.value, "contention": reliable < 1},
            }
        )
    return rows
