import copy
import csv
import io
import json
from dataclasses import dataclass, field

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    ChartType,
    ConfigCategory,
    ConfigValueType,
    InputType,
    Measure,
    MetricDirection,
    MetricVisualization,
    PluginFeatureFlags,
    TaskProgress,
    evaluation_input,
    project_config,
)
from pydantic import ValidationError

from .carbon_intensity import ResolvedIntensity, resolve_intensity
from .config_form import FORM_UI_SCHEMA, ConfigForm
from .data_input_provider import DataFrameProvider
from .interpretation import interpret
from .measurement import MeasurementResult, TrackerSettings
from .model_input_provider import OnnxModel, OnnxModelProvider
from .quality import QualityResult

MODEL_INPUT = "model"
DATASET_INPUT = "test-dataset"

DEFAULT_COUNTRY = "LUX"

# Project settings
COUNTRY_SETTING = "energy_country_iso_code"
REGION_SETTING = "energy_region"
INTENSITY_SETTING = "energy_carbon_intensity_g_per_kwh"
PUE_SETTING = "energy_pue"
CPU_POWER_SETTING = "energy_cpu_power_watts"
ZONE_SETTING = "electricity_maps_zone"
TOKEN_SECRET = "electricity_maps_api_token"

# Metric name -> (unit, direction, description).
# Units are chosen so typical values land between ~0.1 and 1000: the AISC table rounds to three
# decimals and chart axes truncate long labels. Percentages use "percent", because the AISC KPI card
# treats "%" scores <= 1 as fractions and would show -25.3 as -2530%.
METRICS: dict[str, tuple[str, MetricDirection, str]] = {
    "Energy Consumed": ("Wh", MetricDirection.LOWER_IS_BETTER, "Total energy over all measured passes"),
    "Energy per Inference": ("µJ", MetricDirection.LOWER_IS_BETTER, "Energy per predicted row"),
    "CPU Energy": ("Wh", MetricDirection.LOWER_IS_BETTER, "CPU share of the total energy"),
    "RAM Energy": ("Wh", MetricDirection.LOWER_IS_BETTER, "RAM share of the total energy (estimated from RAM size)"),
    "GPU Energy": ("Wh", MetricDirection.LOWER_IS_BETTER, "GPU share of the total energy"),
    "CO2 Emissions": ("mg CO2eq", MetricDirection.LOWER_IS_BETTER, "Total emissions over all measured passes"),
    "Emissions per Inference": ("ng CO2eq", MetricDirection.LOWER_IS_BETTER, "Emissions per predicted row"),
    "Mean Latency": ("ms", MetricDirection.LOWER_IS_BETTER, "Mean latency per batch"),
    "P95 Latency": ("ms", MetricDirection.LOWER_IS_BETTER, "95th percentile latency per batch"),
    "Throughput": ("rows/s", MetricDirection.HIGHER_IS_BETTER, "Predicted rows per second of inference time"),
    "Average Power": ("W", MetricDirection.LOWER_IS_BETTER, "Mean power draw during measurement"),
    "CPU Utilization": (
        "percent",
        MetricDirection.NEUTRAL,
        "Share of the machine's CPU capacity used by the inference",
    ),
    "Background CPU Load": (
        "percent",
        MetricDirection.LOWER_IS_BETTER,
        "Share of the machine's CPU capacity used by other work during measurement",
    ),
    "Carbon Intensity": ("g CO2eq/kWh", MetricDirection.NEUTRAL, "Grid carbon intensity used for emissions"),
    "Model Quality": ("", MetricDirection.HIGHER_IS_BETTER, "Accuracy (classification) or R² (regression)"),
    "Energy Savings vs FP32": ("percent", MetricDirection.HIGHER_IS_BETTER, "Energy per inference saved by INT8"),
    "Quality Delta vs FP32": ("", MetricDirection.HIGHER_IS_BETTER, "INT8 quality minus FP32 quality"),
    # Deliberately a 0-1 fraction with unit "%": the AISC KPI card then shows it as a percentage and
    # colours it green (all reliable), amber or red, so users notice unreliable runs at a glance.
    "Reliable Measurements": (
        "%",
        MetricDirection.HIGHER_IS_BETTER,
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


def contention_error(*measurements: MeasurementResult) -> str | None:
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


@dataclass(slots=True)
class VariantOutput:
    measurement: MeasurementResult
    quality: QualityResult | None = None


@dataclass(slots=True)
class EvaluationOutput:
    intensity: ResolvedIntensity
    variants: list[VariantOutput] = field(default_factory=list)
    config: ConfigForm | None = None
    settings: TrackerSettings | None = None


# Labels are all AISC shows next to each project setting dropdown, so they say what to create.
# AISC lists the definitions bottom-up: the most common settings are at the bottom.
@project_config(
    TOKEN_SECRET,
    "Electricity Maps API token for live intensity: optional, a Secret",
    ConfigCategory.SECRETS,
    ConfigValueType.STRING,
    required=False,
)
@project_config(
    ZONE_SETTING,
    "Electricity Maps zone for live intensity: optional, a String such as GR",
    ConfigCategory.VARIABLES,
    ConfigValueType.STRING,
    required=False,
)
@project_config(
    REGION_SETTING,
    "Region within the country (USA, Canada, Nordics only): optional, a String",
    ConfigCategory.VARIABLES,
    ConfigValueType.STRING,
    required=False,
)
@project_config(
    CPU_POWER_SETTING,
    "CPU power in watts, improves estimates without hardware meters: optional, a Number",
    ConfigCategory.VARIABLES,
    ConfigValueType.NUMBER,
    required=False,
)
@project_config(
    PUE_SETTING,
    "Data-centre PUE (default 1.0): optional, a Number such as 1.4",
    ConfigCategory.VARIABLES,
    ConfigValueType.NUMBER,
    required=False,
)
@project_config(
    INTENSITY_SETTING,
    "Grid carbon intensity in gCO2eq/kWh: optional, a Number",
    ConfigCategory.VARIABLES,
    ConfigValueType.NUMBER,
    required=False,
)
@project_config(
    COUNTRY_SETTING,
    "Country for carbon intensity (default LUX): optional, a String such as GRC",
    ConfigCategory.VARIABLES,
    ConfigValueType.STRING,
    required=False,
)
@evaluation_input(
    name=MODEL_INPUT, label="Model (ONNX)", input_provider_class=OnnxModelProvider, input_type=InputType.MODEL
)
@evaluation_input(
    name=DATASET_INPUT, label="Test Dataset", input_provider_class=DataFrameProvider, input_type=InputType.DATASET
)
class InferenceEnergyPlugin(BaseEvaluationPlugin[ConfigForm]):
    plugin_name = "Inference Energy & Carbon Footprint"
    ui_icon = "eco"
    form_ui_schema = FORM_UI_SCHEMA
    description = """
        Runs the model over the test dataset while [CodeCarbon](https://codecarbon.io) tracks
        energy, and reports energy, CO2 emissions, latency and throughput per variant.
        With **Compare with INT8** a dynamically quantized copy of the model is measured too.

        **How to fill in this page**

        1. **Dataset** (top): pick the test dataset. The plugin reads its columns, so *Target
           Column* below becomes a dropdown.
        2. **Project Configuration**: *optional, leave every dropdown empty to use the defaults*
           (country average for LUX, PUE 1.0). These values are not typed here; they are stored
           once in the project and shared by all its evaluations. To add one:
           **Settings** (left menu) → *Configuration data* → **Variables** (or **Secrets** for the
           API token) → **Add config**. Give it a name, choose the value type the label asks for
           (*String* or *Number*), enter the value and save. Then pick it in the dropdown here.
           An empty dropdown means the project has no value of that type yet.
        3. **Evaluation Settings**: settings for this plugin's evaluations. Each field explains how
           to choose its value. For a quick check the defaults are fine. For numbers you will report,
           set *Minimum Measurement Time* to 30-60 s and *Batch Size* to how the model will be used
           (1 for real-time requests). *Country* and *Carbon Intensity Override* here take
           precedence over the project values.

        | Project setting | Type | Set it when | Example |
        |---|---|---|---|
        | Country | String | the model runs outside Luxembourg | `GRC` |
        | Grid carbon intensity | Number | you know your grid's or supplier's gCO2eq/kWh | `250` |
        | PUE | Number | it runs in a data centre (facility power ÷ IT power) | `1.4` |
        | CPU power | Number | energy is *estimated* and you know your CPU's power draw in watts | `28` |
        | Region | String | the country is the USA, Canada or a Nordic country | `california` |
        | Electricity Maps zone + token | String + Secret | you want live intensity and the sandbox has internet | `GR` |

        **What it means.** Open `results_interpretation.md` under *Artifacts*: it explains whether
        the run is reliable, whether INT8 is worth it, and how to read each chart.

        **Measured or estimated.** Each result has a `measurement_mode` dimension.
        `measured-rapl` / `measured-*` come from hardware counters (Linux hosts started with
        the plugin's `deploy/docker-compose.energy.yml` override). On Docker Desktop
        (macOS, Windows) no counters are visible and energy is `estimated-tdp` from CPU load
        and the CPU's rated power. Set the project's CPU power setting to your chip's
        wattage for a better estimate. Comparisons between variants stay meaningful either way.

        **Run it on its own for clean numbers.** Energy and latency are sensitive to anything else
        using the CPU: other plugins in the same evaluation (they run in parallel), **other
        evaluations running at the same time**, or other work on the host. The plugin measures
        this as *Background CPU Load*. When it exceeds the *Contention Threshold* (default 10%):
        - the affected energy, emissions, latency and throughput results are marked in the
          **Error** column of the results table, with the load that caused it;
        - the *Reliable Measurements* card drops below 100% and turns amber or red;
        - results carry the dimension `contention = true`.

        Check the *Background CPU Load* chart first. If it is above the threshold, re-run the
        evaluation when nothing else is running. For full model metrics (precision, recall, F1, …),
        add the Classification or Regression Performance plugin in a **separate** evaluation.

        **Carbon intensity** (`intensity_source` dimension), first available wins:
        1. `user`: the value in this form, or the project's carbon intensity setting.
           Look up your region on [Electricity Maps](https://app.electricitymaps.com).
        2. `electricity-maps-live`: live value, when the project has an Electricity Maps
           token and zone and the sandbox has internet access.
        3. `country-average`: CodeCarbon's bundled yearly average for the project's
           country (default LUX). Works offline.
    """

    @property
    def feature_flags(self) -> PluginFeatureFlags:
        return PluginFeatureFlags(can_parse_config_from_dataset=True)

    def parse_config_from_dataset(self, file_content: bytes) -> dict | None:
        df = DataFrameProvider(file_content).get_data()
        return ConfigForm(dataset_columns=[str(c) for c in df.columns]).model_dump(mode="json")

    def on_config_change(self, form_data: ConfigForm | None) -> tuple[ConfigForm | None, dict, dict]:
        config_schema, ui_schema = self.get_full_schema()
        ui_schema = copy.deepcopy(ui_schema)
        if form_data is None:
            return None, config_schema, ui_schema

        form_dict = form_data.model_dump() if isinstance(form_data, ConfigForm) else form_data
        columns = form_dict.get("dataset_columns") or []
        target = config_schema.get("properties", {}).get("target_feature")
        if columns and target is not None:
            # Replace the free-text anyOf with a dropdown of dataset columns
            target.pop("anyOf", None)
            target["type"] = "string"
            target["enum"] = ["", *columns]
        return form_data, config_schema, ui_schema

    # ========================== Evaluation ==========================

    def evaluate(self, config_data: dict) -> EvaluationOutput:
        from .measurement import measure_inference
        from .model_input_provider import quantize_int8
        from .onnx_feeds import build_feeds
        from .quality import compute_quality

        config = self.validate_config_form_data(config_data)
        model: OnnxModel | None = self.get_input_data(MODEL_INPUT)
        df = self.get_input_data(DATASET_INPUT)
        if model is None or df is None:
            raise ValueError("Both an ONNX model and a test dataset are required")
        if df.empty:
            raise ValueError("The test dataset is empty")

        target = config.target_feature
        if target is not None and target not in df.columns:
            raise ValueError(f"Target column '{target}' is not in the dataset")
        features = df.drop(columns=[target]) if target else df
        y_true = df[target].to_numpy() if target else None

        intensity = resolve_intensity(
            user_value=config.carbon_intensity_g_per_kwh or self._number_setting(INTENSITY_SETTING),
            api_token=self.get_secret(TOKEN_SECRET),
            zone=self.get_project_setting(ZONE_SETTING),
        )
        settings = TrackerSettings(
            country_iso_code=(
                config.country_iso_code or self.get_project_setting(COUNTRY_SETTING) or DEFAULT_COUNTRY
            ).upper(),
            region=self.get_project_setting(REGION_SETTING) or None,
            tracking_mode=config.tracking_mode.value,
            pue=self._number_setting(PUE_SETTING) or 1.0,
            carbon_intensity_g_per_kwh=intensity.forced_g_per_kwh,
            cpu_power_watts=self._number_setting(CPU_POWER_SETTING),
        )
        self.logger.info("Carbon intensity source: %s, tracker settings: %s", intensity.source.value, settings)

        variants: list[tuple[str, OnnxModel]] = [("fp32", model)]
        if config.compare_int8:
            try:
                variants.append(("int8", quantize_int8(model)))
            except Exception:
                self.logger.exception("INT8 quantization failed; only the original model is measured")

        output = EvaluationOutput(intensity=intensity, config=config, settings=settings)
        for index, (variant, variant_model) in enumerate(variants):
            session = variant_model.session()
            feeds = build_feeds(session, features)

            def on_pass(passes: int, elapsed: float, index: int = index, variant: str = variant) -> None:
                # Measurement ends when both the pass count and the minimum time are reached
                done = min(
                    passes / config.repetitions,
                    elapsed / config.min_duration_seconds if config.min_duration_seconds else 1.0,
                )
                self.report_progress(
                    TaskProgress(
                        progress=min((index + min(done, 1.0)) / len(variants), 1.0),
                        extra={"desc": f"Measuring {variant}", "variant": variant, "passes": passes},
                    )
                )

            measurement = measure_inference(
                variant,
                session,
                feeds,
                len(features),
                settings,
                batch_size=config.batch_size,
                warmup_runs=config.warmup_runs,
                repetitions=config.repetitions,
                min_duration_s=config.min_duration_seconds,
                contention_threshold_pct=config.contention_threshold_pct,
                on_pass=on_pass,
            )
            self.logger.info(
                "%s: %.6f kWh over %d inferences (%s)",
                variant,
                measurement.energy_kwh,
                measurement.inferences,
                measurement.measurement_mode,
            )
            if measurement.contention:
                self.logger.warning(
                    "%s: other work used %.0f%% of the machine's CPU during measurement (threshold %.0f%%), "
                    "so energy and latency are skewed and marked unreliable. Other plugins in the same evaluation and other "
                    "evaluations run in parallel; for clean numbers run this plugin on its own when nothing else is running.",
                    variant,
                    measurement.background_cpu_pct,
                    measurement.contention_threshold_pct,
                )

            quality = None
            if y_true is not None:
                predictions = session.run([session.get_outputs()[0].name], feeds)[0]
                quality = compute_quality(y_true, predictions, config.task_type)
            output.variants.append(VariantOutput(measurement, quality))

        self._upload_reports(output)
        return output

    def _number_setting(self, key: str) -> float | None:
        value = self.get_project_setting(key)
        if value in (None, ""):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            self.logger.warning("Project setting '%s' is not a number: %r", key, value)
            return None

    def _upload_reports(self, output: EvaluationOutput) -> None:
        # Markdown is rendered in the AISC artifacts section
        self.upload_artifact("results_interpretation.md", interpret(output).encode())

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
        self.upload_artifact("energy_summary.csv", buffer.getvalue().encode())

        report = {
            "intensity_source": output.intensity.source.value,
            "variants": [
                {
                    **v.measurement.summary(),
                    "batch_latencies_s": v.measurement.batch_latencies_s,
                    "quality": None if v.quality is None else {"metric": v.quality.metric, "score": v.quality.score},
                }
                for v in output.variants
            ],
        }
        self.upload_artifact("energy_report.json", json.dumps(report, indent=2, default=str).encode())

    # ========================== Metrics ==========================

    def get_metrics(self) -> list[str]:
        return list(METRICS)

    def export_metrics(self, evaluation_output: EvaluationOutput) -> list[Measure]:
        results: list[Measure] = []

        def add(
            name: str,
            score: float,
            variant: str,
            m: MeasurementResult,
            description: str | None = None,
            error: str | None = None,
        ) -> None:
            unit, direction, default_description = METRICS[name]
            if error is None and name in CONTENTION_SENSITIVE:
                error = contention_error(m)
            results.append(
                Measure(
                    name=name,
                    score=float(score),
                    unit=unit or None,
                    direction=direction,
                    description=description or default_description,
                    error=error,
                    dimensions={
                        "variant": variant,
                        "measurement_mode": m.measurement_mode,
                        "intensity_source": evaluation_output.intensity.source.value,
                        "contention": m.contention,
                    },
                )
            )

        for v in evaluation_output.variants:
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
            if v.quality is not None:
                add("Model Quality", v.quality.score, m.variant, m, description=v.quality.metric)

        baseline = next((v for v in evaluation_output.variants if v.measurement.variant == "fp32"), None)
        for v in evaluation_output.variants:
            if baseline is None or v is baseline:
                continue
            m, base = v.measurement, baseline.measurement
            if base.energy_uj_per_inference > 0:
                savings = (
                    (base.energy_uj_per_inference - m.energy_uj_per_inference) / base.energy_uj_per_inference * 100
                )
                add("Energy Savings vs FP32", savings, m.variant, m, error=contention_error(base, m))
            if v.quality is not None and baseline.quality is not None:
                add(
                    "Quality Delta vs FP32",
                    v.quality.score - baseline.quality.score,
                    m.variant,
                    m,
                    description=v.quality.metric,
                )

        measurements = [v.measurement for v in evaluation_output.variants]
        if measurements:
            reliable = sum(not m.contention for m in measurements) / len(measurements)
            worst = max(measurements, key=lambda m: m.background_cpu_pct)
            results.append(
                Measure(
                    name="Reliable Measurements",
                    score=reliable,
                    unit=METRICS["Reliable Measurements"][0],
                    direction=METRICS["Reliable Measurements"][1],
                    description=(
                        f"{sum(not m.contention for m in measurements)} of {len(measurements)} variants measured "
                        f"with background CPU load under {worst.contention_threshold_pct:.0f}% "
                        f"(highest: {worst.background_cpu_pct:.0f}% during {worst.variant})"
                    ),
                    # No variant: it summarises all variants, and a single row makes it a KPI card in AISC
                    dimensions={
                        "intensity_source": evaluation_output.intensity.source.value,
                        "contention": reliable < 1,
                    },
                )
            )

        return results

    def get_metric_visualizations(self, config_data: dict) -> list[MetricVisualization]:
        def bars(metrics: list[str], title: str, description: str) -> MetricVisualization:
            return MetricVisualization(
                chart_type=ChartType.BARS,
                metrics=metrics,
                title=title,
                description=description,
                group_by_dimensions=["variant"],
            )

        try:
            config = self.validate_config_form_data(config_data)
        except ValidationError:
            config = None
        threshold = config.contention_threshold_pct if config is not None else ConfigForm().contention_threshold_pct

        visualizations = [
            bars(
                ["Background CPU Load"],
                "Background CPU Load (%) - check first",
                f"Other work's share of the machine's CPU while measuring. Above {threshold:.0f}% the energy "
                "and latency results are unreliable: re-run when no other evaluation or plugin is running.",
            ),
            bars(["Energy per Inference"], "Energy per Inference (µJ)", "Lower is better"),
            bars(["Emissions per Inference"], "Emissions per Inference (ng CO2eq)", "Lower is better"),
            bars(["Mean Latency", "P95 Latency"], "Latency per Batch (ms)", "Lower is better"),
            bars(["Throughput"], "Throughput (rows/s)", "Higher is better"),
        ]

        if config is not None and config.target_feature:
            visualizations.append(bars(["Model Quality"], "Model Quality", "Accuracy or R², higher is better"))
        if config is not None and config.compare_int8:
            visualizations.append(
                bars(
                    ["Energy Savings vs FP32"], "INT8 Energy Savings (%)", "Energy per inference saved by quantization"
                )
            )

        visualizations.append(
            MetricVisualization(chart_type=ChartType.TABLE, metrics=self.get_metrics(), title="All Metrics")
        )
        return visualizations
