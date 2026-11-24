"""The report files: energy_summary.csv, energy_report.json and the plain-language results_interpretation.md.

Their names, columns and keys are part of the AISC contract (see tests/contract/baseline.json).
"""

import csv
import io
import json
from typing import TYPE_CHECKING, Any, Protocol

from .carbon import IntensitySource
from .measures import idle_reached_text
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
        row.update(_extra_fields(v, flat=True))
        if v.quality is not None:
            row.update(quality_metric=v.quality.metric, quality_score=v.quality.score)
        # Further metrics, only when there are several, so single-metric files keep their columns
        for index, q in enumerate(v.qualities[1:], start=2):
            row[f"quality_{index}_metric"] = q.metric
            row[f"quality_{index}_score"] = q.score
        rows.append(row)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list({k: None for r in rows for k in r}))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def _extra_fields(v: "VariantOutput", *, flat: bool) -> dict[str, Any]:
    """Idle baseline, estimate basis and adapter details, only when a run has them (AISC ONNX runs don't)."""
    m = v.measurement
    extra: dict[str, Any] = {}
    if m.idle_cpu_pct is not None:
        extra.update(idle_cpu_pct=m.idle_cpu_pct)
    if m.estimate_basis is not None:
        if flat:
            extra.update({f"estimate_{k}": val for k, val in m.estimate_basis.items() if k != "description"})
        else:
            extra["estimate_basis"] = m.estimate_basis
    if v.details:
        if flat:
            extra.update({k: (", ".join(val) if isinstance(val, list) else val) for k, val in v.details.items()})
        else:
            extra["details"] = v.details
    return extra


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
                **_extra_fields(v, flat=False),
                "quality": None if v.quality is None else {"metric": v.quality.metric, "score": v.quality.score},
                **(
                    {
                        "qualities": [
                            {"metric": q.metric, "score": q.score, "higher_is_better": q.higher_is_better}
                            for q in v.qualities
                        ]
                    }
                    if len(v.qualities) > 1
                    else {}
                ),
            }
            for v in output.variants
        ],
    }
    return json.dumps(report, indent=2, default=str).encode()


# Rules of thumb for the verdict. Energy differences below this are treated as no clear difference,
# because repeated runs of the same model vary by a few percent.
SAVINGS_CLEAR_PCT = 5.0
# Quality drops up to a metric's `negligible` (default 0.01 for accuracy or R²) are treated as negligible,
# up to twice that as small
QUALITY_NEGLIGIBLE = 0.01
# Scale for absolute figures, so tiny per-inference values become tangible
SCALE_INFERENCES = 1_000_000_000
SCALE_LABEL = "1B"

MODE_EXPLANATIONS = {
    "measured-rapl": "measured for the CPU package with its hardware energy counters (Intel/AMD RAPL); RAM is "
    "always estimated from its size, never measured",
    "measured-powermetrics": "measured with Apple's powermetrics",
    "measured-windows-emi": "measured with Windows' energy meter",
    "measured-power-gadget": "measured with Intel Power Gadget",
    "estimated-tdp": "estimated from CPU load and the CPU's rated power (TDP), because no hardware energy "
    "counters were visible",
    "estimated-user-power": "estimated from CPU load and the CPU power set in the project settings",
    "estimated-per-token": "estimated per output token from a model of the serving hardware, not measured",
    "estimated-per-request": "estimated per request from a model of the serving hardware, not measured",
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


def _metric_names(variants: list["VariantOutput"]) -> list[str]:
    """Every metric scored for any variant, in first-seen order."""
    return list(dict.fromkeys(q.metric for v in variants for q in v.qualities))


def _quality_section(variants: list["VariantOutput"]) -> list[str]:
    """A table of every metric per variant; only used when a run has several metrics."""
    names = _metric_names(variants)
    direction = {q.metric: q.higher_is_better for v in variants for q in v.qualities}
    header = " | ".join(f"{n} ({'higher' if direction[n] else 'lower'} is better)" for n in names)
    lines = [
        f"The first metric, **{names[0]}**, is the primary one: it drives the comparison above.",
        "",
        f"| Variant | {header} |",
        "|---|" + "---|" * len(names),
    ]
    for v in variants:
        scores = {q.metric: q.score for q in v.qualities}
        cells = " | ".join(f"{scores[n]:.4f}" if n in scores else "—" for n in names)
        lines.append(f"| {v.measurement.variant} | {cells} |")
    return lines


def _missing_quality_notes(variants: list["VariantOutput"]) -> list[str]:
    """Metrics that were scored for some variants but failed for others."""
    notes = []
    for name in _metric_names(variants):
        missing = [v.measurement.variant for v in variants if name not in {q.metric for q in v.qualities}]
        if missing:
            notes.append(f"- **{name}** could not be scored for {', '.join(missing)} (see the log).")
    return notes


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
        base_scores = {q.metric: q for q in base.qualities}
        pairs = [(q, base_scores[q.metric]) for q in v.qualities if q.metric in base_scores]
        if pairs:
            line += "; " + ", ".join(
                f"{q.metric} {q.score:.4f} vs {bq.score:.4f}" + ("" if q.higher_is_better else " (lower is better)")
                for q, bq in pairs
            )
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


def _estimate_reliability(measurements: list[MeasurementResult]) -> list[str]:
    return [
        (
            "**Energy and emissions are estimates, not measurements** (see below), so other work on this "
            "machine doesn't affect them. Latency and throughput are measured, and include the network and "
            "the endpoint's own load at the time."
        )
    ]


def _reliability_section(measurements: list[MeasurementResult]) -> list[str]:
    if all(m.estimate_basis is not None for m in measurements):
        return _estimate_reliability(measurements)
    lines = (
        _idle_reliability(measurements)
        if all(m.idle_cpu_pct is not None for m in measurements)
        else _load_reliability(measurements)
    )
    reached = [m for m in measurements if m.idle_reached_run]
    if not reached:
        return lines
    # The load check passed or failed on its own; the idle reading makes these variants unreliable anyway
    return [line for line in lines if not line.startswith("**Reliable.**")] + [
        f"> ⚠️ **Not reliable ({m.variant}).** {_sentence(idle_reached_text(m))}." for m in reached
    ]


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _load_reliability(measurements: list[MeasurementResult]) -> list[str]:
    contended = [m for m in measurements if m.busy_background]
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


def _idle_reliability(measurements: list[MeasurementResult]) -> list[str]:
    """Work that ran in another process on this machine: contention is judged on the idle machine."""
    contended = [m for m in measurements if m.busy_background]
    threshold = measurements[0].contention_threshold_pct
    if not contended:
        highest = max(m.background_cpu_pct for m in measurements)
        return [
            (
                f"**Reliable.** Before measuring, with no requests, the machine used at most {highest:.0f}% of its "
                f"CPU (threshold {threshold:.0f}%), so little other work was running."
            )
        ]
    loads = ", ".join(f"{m.background_cpu_pct:.0f}% before {m.variant}" for m in contended)
    return [
        (
            f"> ⚠️ **Not reliable.** The machine was already busy before measuring ({loads}; threshold "
            f"{threshold:.0f}%). Energy covers the CPU package and RAM of the machine, not one process, so that "
            "other work is counted too. "
            "Re-run when nothing else is running."
        ),
    ]


def _estimate_section(measurements: list[MeasurementResult]) -> list[str]:
    """How estimated energy was obtained: the method and every input, per variant."""
    lines = [
        (
            "> ⚠️ The work ran where this machine can't measure it (for example a remote endpoint), so **energy "
            "and emissions are estimated from a model of the serving hardware**. Treat them as an order of "
            "magnitude, and compare variants only when they were estimated the same way."
        ),
        "",
    ]
    for m in measurements:
        basis = m.estimate_basis
        if basis is None:
            continue
        lines.append(f"**{m.variant}**: {basis.get('description', 'estimated')}")
        lines.append("")
        inputs = {k: val for k, val in basis.items() if k != "description"}
        if inputs:
            lines += ["| Input | Value |", "|---|---|"]
            lines += [f"| {k.replace('_', ' ')} | {val} |" for k, val in inputs.items()]
            lines.append("")
    return lines


def _details_line(variants: list["VariantOutput"]) -> list[str]:
    parts = []
    for v in variants:
        if not v.details:
            continue
        counts = [f"{val:,} {k.replace('_', ' ')}" for k, val in v.details.items() if isinstance(val, int | float)]
        names = [", ".join(val) for k, val in v.details.items() if isinstance(val, list) and val]
        text = ", ".join(counts) + (f" (served by {'; '.join(names)})" if names else "")
        parts.append(f"{v.measurement.variant}: {text}")
    return [f"- **Counted in the measured requests**: {'; '.join(parts)}."] if parts else []


def _idle_line(measurements: list[MeasurementResult]) -> list[str]:
    lines = []
    for m in measurements:
        if m.idle_power_w is None:
            continue
        gross_j = m.gross_kwh * 3_600_000
        share = min(m.idle_power_w * m.duration_s / gross_j * 100, 100.0) if gross_j > 0 else 0.0
        load = f" and used {m.idle_cpu_pct:.0f}% of its CPU" if m.idle_cpu_pct is not None else ""
        lines.append(
            f"- **Idle baseline** ({m.variant}): before measuring, the machine drew {m.idle_power_w:.1f} W{load} "
            f"with no {'inference' if m.unit == 'inference' else 'requests'} running. Gross energy (CPU package + "
            f"RAM) includes this idle draw, about {share:.0f}% of it; the energy figures are the part above idle, "
            "and the Gross Energy figures keep it in."
        )
    return lines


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
    negligible = QUALITY_NEGLIGIBLE
    lower_is_better = ""
    if base.quality is not None and int8.quality is not None:
        change = int8.quality.score - base.quality.score
        negligible = base.quality.negligible
        # A drop is a change for the worse: down for accuracy, up for an error rate such as FNMR
        quality_drop = -change if base.quality.higher_is_better else change
        metric = base.quality.metric
        if not base.quality.higher_is_better:
            lower_is_better = f" (for {metric}, lower is better, so a drop is an increase)"
        if quality_drop <= negligible:
            impact = "a negligible change"
        elif quality_drop <= 2 * negligible:
            impact = "a small drop"
        else:
            impact = "a significant drop"
        lines.append(
            f"{metric} goes from {base.quality.score:.4f} to {int8.quality.score:.4f} ({change:+.2g}), {impact}."
        )

    if savings >= SAVINGS_CLEAR_PCT and (quality_drop is None or quality_drop <= negligible):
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
        f"quality drops up to {negligible:g} as negligible{lower_is_better}."
    )
    return lines


def _variant_row(v: "VariantOutput") -> str:
    m = v.measurement
    energy_wh = m.energy_uj_per_inference * SCALE_INFERENCES / KWH_TO_UJ * 1000
    emissions_g = m.emissions_ng_per_inference * SCALE_INFERENCES / 1e9
    quality = f"{v.quality.score:.4f}" if v.quality is not None else "—"
    per_unit = m.energy_uj_per_inference
    energy = f"{per_unit:.3g} µJ"
    latency = f"{m.mean_latency_ms:.3g} ms"
    # Per-token or per-request work (e.g. an LLM) takes joules and seconds; inference rows keep their units
    if m.unit != "inference":
        if per_unit >= 1e3:
            energy = f"{per_unit / 1e6:.3g} J"
        if m.mean_latency_ms >= 1000:
            latency = f"{m.mean_latency_ms / 1000:.3g} s"
    energy_scaled, emissions_scaled = f"{energy_wh:.3g} Wh", f"{emissions_g:.3g} g"
    if m.unit != "inference":
        energy_scaled = _with_prefix(energy_wh, ("Wh", "kWh", "MWh", "GWh"))
        emissions_scaled = _with_prefix(emissions_g, ("g", "kg", "t", "kt"))
    return (
        f"| {m.variant} | {energy} | {energy_scaled} | {emissions_scaled} "
        f"| {latency} | {m.throughput:,.0f} | {quality} |"
    )


def _with_prefix(value: float, units: tuple[str, ...]) -> str:
    """1.5e6 Wh -> '1.5 MWh': steps of 1000 through `units`."""
    index = 0
    while abs(value) >= 1000 and index < len(units) - 1:
        value /= 1000
        index += 1
    return f"{value:.3g} {units[index]}"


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
    if has("location"):
        rows.append(
            (
                "Where the model runs",
                getattr(config.location, "value", config.location),
                "same machine: energy measured; remote: estimated",
            )
        )
    if has("prompt_template"):
        template = str(config.prompt_template).replace("|", "\\|").replace("\n", " ")
        rows.append(("Prompt template", f"`{template[:80]}`", "what each request asks"))
    if has("max_tokens"):
        rows.append(("Max output tokens", str(config.max_tokens), "longer answers cost more per request"))
    if has("functional_unit"):
        rows.append(
            ("Functional unit", getattr(config.functional_unit, "value", config.functional_unit), "what 'per' means")
        )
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
    if has("warmup_requests"):
        rows.append(("Warm-up requests", str(config.warmup_requests), "excluded from the measurement"))
    if has("idle_baseline_seconds") and m.estimate_basis is None:
        idle = f"{config.idle_baseline_seconds:g} s" if config.idle_baseline_seconds else "none (gross only)"
        rows.append(("Idle baseline", idle, "machine power and load before measuring"))
    if has("contention_threshold_pct"):
        rows.append(
            ("Contention threshold", f"{config.contention_threshold_pct:g}%", "above it, results are unreliable")
        )
    if has("tracking_mode"):
        rows.append(
            (
                "Tracking mode",
                getattr(config.tracking_mode, "value", config.tracking_mode),
                "'machine': gross energy; the idle baseline gives the part above idle",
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
    if has("min_duration_seconds") and config.min_duration_seconds < 30 and m.estimate_basis is None:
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

    lines = ["# What these results mean", ""]
    if any(m.estimate_basis is not None for m in measurements):
        lines += ["## Estimated, not measured", "", *_estimate_section(measurements)]
    lines += ["## Can you trust them?", ""]
    lines += _reliability_section(measurements)
    lines += [""]

    if base is not None and int8 is not None:
        lines += ["## Should you use INT8?", ""]
        lines += [*(f"{line}\n" for line in _int8_section(base, int8))]
    if len(variants) > 1 and not _is_int8_pair(variants):
        lines += ["## How the variants compare", "", *_comparison_section(variants, unit), ""]

    if any(len(v.qualities) > 1 for v in variants):
        lines += ["## Quality metrics", "", *_quality_section(variants), ""]

    scaled = f"{SCALE_INFERENCES:,} predictions" if inference else f"{SCALE_INFERENCES:,} {plural(unit)}"
    lines += [
        "## The numbers at scale",
        "",
        (
            f"Per-{unit} values are tiny, so here they are scaled to {scaled}:"
            if inference
            else f"Here the per-{unit} values are scaled to {scaled}:"
        ),
        "",
        (
            f"| Variant | Energy per {unit} | Energy per {SCALE_LABEL} | CO2 per {SCALE_LABEL} "
            f"| {'Mean latency (batch)' if inference else 'Mean latency per call'} | Throughput ({'rows' if inference else plural(unit)}/s) | Quality |"
        ),
        "|---|---|---|---|---|---|---|",
        *(_variant_row(v) for v in variants),
        "",
        "## How the numbers were obtained",
        "",
        f"- **Energy** was {MODE_EXPLANATIONS.get(first.measurement_mode, first.measurement_mode)}."
        + (
            " Treat absolute values as estimates; comparisons between variants mostly reflect run time and CPU load."
            if first.measurement_mode.startswith("estimated") and first.estimate_basis is None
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
        + ", ".join(
            f"{m.variant} {m.passes:,} {'pass' if m.passes == 1 and not inference else 'passes'} in {m.duration_s:.1f} s"
            for m in measurements
        )
        + ".",
    ]
    lines += _idle_line(measurements)
    lines += _details_line(variants)
    lines += _missing_quality_notes(variants)
    if output.export_note:
        lines.append(f"- **Monitoring export**: {output.export_note}")
    lines += [f"- **Setting ignored**: {note}" for note in output.notes]
    cpu_model = str(first.hardware.get("cpu_model") or "")
    if "VirtualApple" in cpu_model and first.estimate_basis is None:
        lines.append(
            "- The CPU reports as *VirtualApple*: the eval worker ran x86 code under emulation on Apple "
            "Silicon. Latency and energy differ from native hardware"
            + (", and the INT8 vs FP32 comparison may too." if inference else ".")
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
