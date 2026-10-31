"""The report files: energy_summary.csv, energy_report.json and the plain-language results_interpretation.md.

Their names, columns and keys are part of the AISC contract (see tests/contract/baseline.json).
"""

import csv
import io
import json
from typing import TYPE_CHECKING, Any, Protocol

from .carbon import IntensitySource
from .result import CONTENTION_THRESHOLD_PCT, KWH_TO_UJ, MeasurementResult

if TYPE_CHECKING:
    from .result import EvaluationOutput, VariantOutput


class RunConfig(Protocol):
    """The run settings the interpretation reports, read by attribute.

    Every attribute is optional: "Settings used" lists only those the config has. The AISC ConfigForm has
    them all; the CLI has no target column, INT8 switch or single batch size.
    """

    target_feature: str | None
    compare_int8: bool
    batch_size: int
    warmup_runs: int
    repetitions: int
    min_duration_seconds: float
    contention_threshold_pct: float
    tracking_mode: Any  # an enum with .value, or a plain string


def summary_csv(output: "EvaluationOutput") -> bytes:
    """energy_summary.csv: one row per variant with every summary figure."""
    rows = []
    for v in output.variants:
        row = v.measurement.summary()
        row.pop("hardware")
        row["intensity_source"] = output.intensity.source.value
        if v.quality is not None:
            row.update(quality_metric=v.quality.metric, quality_score=v.quality.score)
        rows.append(row)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list({k: None for r in rows for k in r}))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def report_json(output: "EvaluationOutput") -> bytes:
    """energy_report.json: the summary plus every batch latency and the hardware details."""
    report = {
        "intensity_source": output.intensity.source.value,
        # Only for units other than "inference", so the AISC report keeps its keys
        **({"unit": _unit(output)} if _unit(output) != "inference" else {}),
        "variants": [
            {
                **v.measurement.summary(),
                "batch_latencies_s": v.measurement.batch_latencies_s,
                "quality": None if v.quality is None else {"metric": v.quality.metric, "score": v.quality.score},
            }
            for v in output.variants
        ],
    }
    return json.dumps(report, indent=2, default=str).encode()


# Rules of thumb for the verdict. Energy differences below this are treated as no clear difference,
# because repeated runs of the same model vary by a few percent.
SAVINGS_CLEAR_PCT = 5.0
# Quality drops up to this (accuracy or R²) are treated as negligible
QUALITY_NEGLIGIBLE = 0.01
QUALITY_SMALL = 0.02
# Scale for absolute figures, so tiny per-inference values become tangible
SCALE_INFERENCES = 1_000_000_000
SCALE_LABEL = "1B"

MODE_EXPLANATIONS = {
    "measured-rapl": "measured with the CPU's hardware energy counters (Intel/AMD RAPL)",
    "measured-powermetrics": "measured with Apple's powermetrics",
    "measured-windows-emi": "measured with Windows' energy meter",
    "measured-power-gadget": "measured with Intel Power Gadget",
    "estimated-tdp": "estimated from CPU load and the CPU's rated power (TDP), because no hardware energy "
    "counters were visible",
    "estimated-user-power": "estimated from CPU load and the CPU power set in the project settings",
}

INTENSITY_EXPLANATIONS = {
    IntensitySource.USER: "the value you set",
    IntensitySource.ELECTRICITY_MAPS_LIVE: "the live value from Electricity Maps",
    IntensitySource.COUNTRY_AVERAGE: "CodeCarbon's yearly average for the country",
}


def _pct_change(new: float, base: float) -> float:
    return (new - base) / base * 100 if base else 0.0


def _faster_or_slower(change_pct: float) -> str:
    return f"{abs(change_pct):.0f}% {'slower' if change_pct > 0 else 'faster'}"


def _unit(output: "EvaluationOutput") -> str:
    return output.variants[0].measurement.unit if output.variants else "inference"


def plural(unit: str) -> str:
    """'search' -> 'searches', 'token' -> 'tokens'."""
    return unit + ("es" if unit.endswith(("s", "x", "ch", "sh")) else "s")


def _is_int8_pair(variants: list["VariantOutput"]) -> bool:
    return {v.measurement.variant for v in variants} == {"fp32", "int8"}


def _less(change_pct: float) -> str:
    """-60 -> '60% less'; -99.8 -> '500× less', since percentages near 100 hide the size of the gap."""
    ratio = 100 / (100 + change_pct) if change_pct > -100 else float("inf")
    return f"{ratio:.0f}× less" if ratio >= 3 else f"{-change_pct:.0f}% less"


def _more(change_pct: float) -> str:
    """+40 -> '40% more'; +400 -> '5× more'."""
    ratio = 1 + change_pct / 100
    return f"{ratio:.0f}× more" if ratio >= 3 else f"{change_pct:.0f}% more"


def _comparison_section(variants: list["VariantOutput"], unit: str) -> list[str]:
    """Each variant against the first, on energy and time per unit, for any set of variants."""
    base = variants[0]
    b = base.measurement
    lines = [f"Compared with **{b.variant}**, the first variant:", ""]
    for v in variants[1:]:
        m = v.measurement
        change = _pct_change(m.energy_uj_per_inference, b.energy_uj_per_inference)
        if change <= -SAVINGS_CLEAR_PCT:
            energy = f"**{_less(change)} energy** per {unit}"
        elif change >= SAVINGS_CLEAR_PCT:
            energy = f"**{_more(change)} energy** per {unit}"
        else:
            energy = f"**about the same energy** per {unit} ({change:+.1f}%)"
        # Time per unit, not per batch: batches differ in size between variants
        time_change = _pct_change(b.throughput, m.throughput) if m.throughput else 0.0
        time = f"{_more(time_change) if time_change > 0 else _less(time_change)} time"
        line = f"- **{m.variant}** uses {energy} and takes {time} per {unit}"
        if v.quality is not None and base.quality is not None:
            line += f"; {v.quality.metric} {v.quality.score:.4f} vs {base.quality.score:.4f}"
        lines.append(line + ".")

    best = min(variants, key=lambda v: v.measurement.energy_uj_per_inference)
    unreliable = any(v.measurement.contention for v in variants)
    label = "Lowest energy (provisional, results not reliable)" if unreliable else "Lowest energy"
    lines += [
        "",
        f"**{label}: {best.measurement.variant}**, at {best.measurement.energy_uj_per_inference:.3g} µJ per {unit}.",
        "",
        f"Rule of thumb: energy differences under {SAVINGS_CLEAR_PCT:.0f}% count as no clear difference.",
    ]
    return lines


def _reliability_section(measurements: list[MeasurementResult]) -> list[str]:
    contended = [m for m in measurements if m.contention]
    threshold = measurements[0].contention_threshold_pct
    if not contended:
        highest = max(m.background_cpu_pct for m in measurements)
        return [
            (
                "**Reliable.** Other work used at most "
                f"{highest:.0f}% of the machine's CPU while measuring (threshold {threshold:.0f}%), "
                "so the energy and latency figures reflect the model."
            )
        ]
    loads = ", ".join(f"{m.background_cpu_pct:.0f}% of the machine's CPU during {m.variant}" for m in contended)
    return [
        (
            f"> ⚠️ **Not reliable.** Other work competed for the CPU while measuring ({loads}; threshold {threshold:.0f}%). "
            "Energy, emissions, latency and throughput are skewed, and the comparison below may be wrong: "
            "a parallel evaluation once turned a 14% INT8 saving into a −163% loss. "
            "Re-run this evaluation when no other evaluation or plugin is running."
        ),
    ]


def _int8_section(base: "VariantOutput", int8: "VariantOutput") -> list[str]:
    b, m = base.measurement, int8.measurement
    savings = -_pct_change(m.energy_uj_per_inference, b.energy_uj_per_inference)
    latency = _pct_change(m.mean_latency_ms, b.mean_latency_ms)

    if savings >= SAVINGS_CLEAR_PCT:
        energy = f"INT8 uses **{savings:.0f}% less energy** per inference than FP32"
    elif savings <= -SAVINGS_CLEAR_PCT:
        energy = f"INT8 uses **{-savings:.0f}% more energy** per inference than FP32"
    else:
        energy = f"INT8 and FP32 use **about the same energy** per inference ({savings:+.1f}%)"
    lines = [f"{energy}, and is {_faster_or_slower(latency)} per batch."]

    quality_drop = None
    if base.quality is not None and int8.quality is not None:
        quality_drop = base.quality.score - int8.quality.score
        metric = base.quality.metric
        if quality_drop <= QUALITY_NEGLIGIBLE:
            impact = "a negligible change"
        elif quality_drop <= QUALITY_SMALL:
            impact = "a small drop"
        else:
            impact = "a significant drop"
        lines.append(
            f"{metric} goes from {base.quality.score:.4f} to {int8.quality.score:.4f} ({-quality_drop:+.2g}), {impact}."
        )

    if savings >= SAVINGS_CLEAR_PCT and (quality_drop is None or quality_drop <= QUALITY_NEGLIGIBLE):
        verdict = "**Verdict: INT8 is worth it.** It saves energy" + (
            " without a meaningful loss in quality."
            if quality_drop is not None
            else "; set a target column to check quality too."
        )
    elif savings >= SAVINGS_CLEAR_PCT:
        verdict = (
            "**Verdict: a trade-off.** INT8 saves energy but loses quality. Decide whether the "
            f"{quality_drop:.3f} drop is acceptable for your use."
        )
    elif savings <= -SAVINGS_CLEAR_PCT:
        verdict = (
            "**Verdict: keep FP32.** Dynamic INT8 quantization costs more than it saves here. This is common "
            "for small models, where quantizing activations on every call outweighs the cheaper arithmetic."
        )
    else:
        verdict = "**Verdict: no clear gain.** INT8 doesn't change the energy use meaningfully; keep FP32."
    if b.contention or m.contention:
        verdict = verdict.replace("**Verdict:", "**Provisional verdict (results not reliable):", 1)
    lines.append(verdict)
    lines.append(
        f"Rules of thumb: energy differences under {SAVINGS_CLEAR_PCT:.0f}% count as no clear difference, and "
        f"quality drops up to {QUALITY_NEGLIGIBLE} as negligible."
    )
    return lines


def _variant_row(v: "VariantOutput") -> str:
    m = v.measurement
    energy_wh = m.energy_uj_per_inference * SCALE_INFERENCES / KWH_TO_UJ * 1000
    emissions_g = m.emissions_ng_per_inference * SCALE_INFERENCES / 1e9
    quality = f"{v.quality.score:.4f}" if v.quality is not None else "—"
    return (
        f"| {m.variant} | {m.energy_uj_per_inference:.3g} µJ | {energy_wh:.3g} Wh | {emissions_g:.3g} g "
        f"| {m.mean_latency_ms:.3g} ms | {m.throughput:,.0f} | {quality} |"
    )


def _settings_section(output: "EvaluationOutput") -> list[str]:
    config: RunConfig | None = output.config
    settings = output.settings
    if config is None:
        return []
    m = output.variants[0].measurement
    unit = _unit(output)

    def has(name: str) -> bool:
        return hasattr(config, name)

    rows = []
    if has("target_feature"):
        rows.append(("Target column", config.target_feature or "none (no quality check)", "enables model quality"))
    if has("compare_int8"):
        rows.append(("Compare with INT8", "yes" if config.compare_int8 else "no", "adds the INT8 comparison"))
    if has("batch_size"):
        batch = f"{config.batch_size} rows" if config.batch_size else f"whole dataset ({m.rows:,} rows)"
        rows.append(("Batch size", batch, f"energy per {unit} depends strongly on it"))
    if has("warmup_runs"):
        rows.append(("Warm-up passes", str(config.warmup_runs), "excluded from the measurement"))
    if has("repetitions") and has("min_duration_seconds"):
        rows.append(
            (
                "Measured passes / minimum time",
                f"{config.repetitions} / {config.min_duration_seconds:g} s",
                "longer runs give steadier energy readings",
            )
        )
    if has("contention_threshold_pct"):
        rows.append(
            ("Contention threshold", f"{config.contention_threshold_pct:g}%", "above it, results are unreliable")
        )
    if has("tracking_mode"):
        rows.append(
            (
                "Tracking mode",
                getattr(config.tracking_mode, "value", config.tracking_mode),
                "'process' counts only this evaluation's share",
            )
        )
    if settings is not None:
        rows.append(("Country / PUE", f"{settings.country_iso_code} / {settings.pue:g}", "used for emissions"))
    lines = [
        "## Settings used",
        "",
        "| Setting | Value | Why it matters |",
        "|---|---|---|",
        *(f"| {name} | {value} | {why} |" for name, value, why in rows),
        "",
    ]
    tips = []
    if has("min_duration_seconds") and config.min_duration_seconds < 30:
        tips.append(
            f"The minimum time was {config.min_duration_seconds:g} s: fine for a quick check, but use 30-60 s "
            "for numbers you will report."
        )
    if has("batch_size") and config.batch_size == 0:
        tips.append(
            "The whole dataset ran as one batch, the most efficient case. If the model will serve single "
            f"requests, re-run with batch size 1 to see the energy per {unit} in that setting."
        )
    if has("contention_threshold_pct") and config.contention_threshold_pct > CONTENTION_THRESHOLD_PCT:
        tips.append(
            f"The contention threshold was raised to {config.contention_threshold_pct:g}%, so more background "
            "load was accepted."
        )
    lines += [*(f"- {tip}" for tip in tips), ""] if tips else []
    lines.append("See the README section *Choosing the settings* for what each setting does.")
    return lines


def interpret(output: "EvaluationOutput", *, charts: bool = True) -> str:
    """Markdown report explaining what the run's results mean.

    `charts`: add the guide to the AISC results page's charts; front-ends without charts pass False.
    """
    variants = output.variants
    unit = _unit(output)
    inference = unit == "inference"
    measurements = [v.measurement for v in variants]
    first = measurements[0]
    base = next((v for v in variants if v.measurement.variant == "fp32"), None)
    int8 = next((v for v in variants if v.measurement.variant == "int8"), None)

    lines = ["# What these results mean", "", "## Can you trust them?", ""]
    lines += _reliability_section(measurements)
    lines += [""]

    if base is not None and int8 is not None:
        lines += ["## Should you use INT8?", ""]
        lines += [*(f"{line}\n" for line in _int8_section(base, int8))]
    if len(variants) > 1 and not _is_int8_pair(variants):
        lines += ["## How the variants compare", "", *_comparison_section(variants, unit), ""]

    scaled = f"{SCALE_INFERENCES:,} predictions" if inference else f"{SCALE_INFERENCES:,} {plural(unit)}"
    lines += [
        "## The numbers at scale",
        "",
        f"Per-{unit} values are tiny, so here they are scaled to {scaled}:",
        "",
        (
            f"| Variant | Energy per {unit} | Energy per {SCALE_LABEL} | CO2 per {SCALE_LABEL} "
            f"| Mean latency (batch) | Throughput ({'rows' if inference else plural(unit)}/s) | Quality |"
        ),
        "|---|---|---|---|---|---|---|",
        *(_variant_row(v) for v in variants),
        "",
        "## How the numbers were obtained",
        "",
        f"- **Energy** was {MODE_EXPLANATIONS.get(first.measurement_mode, first.measurement_mode)}."
        + (
            " Treat absolute values as estimates; comparisons between variants mostly reflect run time and CPU load."
            if first.measurement_mode.startswith("estimated")
            else ""
        ),
        (
            f"- **Emissions** are energy × {first.carbon_intensity_g_per_kwh:.0f} g CO2eq/kWh, "
            f"{INTENSITY_EXPLANATIONS.get(output.intensity.source, output.intensity.source.value)}."
        ),
        (
            f"- After warm-up, each variant ran over the {first.rows:,} rows repeatedly: "
            if inference
            else "- After warm-up, each variant repeated its batches: "
        )
        + ", ".join(f"{m.variant} {m.passes:,} passes in {m.duration_s:.1f} s" for m in measurements)
        + ".",
    ]
    cpu_model = str(first.hardware.get("cpu_model") or "")
    if "VirtualApple" in cpu_model:
        lines.append(
            "- The CPU reports as *VirtualApple*: the eval worker ran x86 code under emulation on Apple "
            "Silicon. Latency and energy differ from native hardware, and the INT8 vs FP32 comparison may "
            "too."
        )

    lines += ["", *_settings_section(output)]

    if not charts:
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "## Reading the charts",
        "",
        "- **Background CPU Load**: check first. Above the threshold, the other results are unreliable.",
        (
            "- **Energy / Emissions per Inference**: the fair comparison between variants (lower is better). "
            "Totals depend on how many passes each variant completed, so don't compare *Energy Consumed*."
        ),
        (
            "- **Latency per Batch**: time for one batch (the whole dataset when batch size is 0). "
            "P95 shows the slow outliers."
        ),
        "- **Throughput**: rows predicted per second of inference time (higher is better).",
        "- **Model Quality**: accuracy or R² on the test dataset, to weigh energy against quality.",
        "- **INT8 Energy Savings**: positive means INT8 saves energy; negative means it costs more.",
        "",
        "Chart axes don't always start at zero, so check the values, not just the bar heights.",
    ]
    return "\n".join(lines) + "\n"
