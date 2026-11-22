import copy
import json
import re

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

from ..adapters.onnx_tabular import OnnxModel
from ..core.carbon import resolve_intensity, valid_zone
from ..core.measure import TrackerSettings
from ..core.measures import CONTENTION_SENSITIVE, METRICS, contention_error, measure_rows

# Re-exported: the AISC contract's measure definitions live in core.measures
__all__ = ["CONTENTION_SENSITIVE", "METRICS", "InferenceEnergyPlugin", "contention_error"]
from ..core.report import interpret, report_json, summary_csv
from ..core.result import EvaluationOutput, VariantOutput
from .aisc_form import FORM_UI_SCHEMA, ConfigForm
from .aisc_inputs import DataFrameProvider, OnnxModelProvider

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
MONITORING_URL_SETTING = "monitoring_endpoint_url"
MONITORING_KEY_SECRET = "monitoring_api_key"
PACKAGE_NAME = "energy-footprint"
# Column names that are almost certainly the label, for a clearer error when no target column is set
LABEL_COLUMNS = {"target", "label", "labels", "y", "class"}
# CodeCarbon regions are names such as "california" or "quebec"
REGION_PATTERN = re.compile(r"^[A-Za-z][A-Za-z _-]{0,40}$")


# Labels are all AISC shows next to each project setting dropdown, so they say what to create.
# AISC lists the definitions bottom-up: the most common settings are at the bottom.
@project_config(
    MONITORING_KEY_SECRET,
    "Monitoring API key (sent as X-Api-Key): optional, a Secret",
    ConfigCategory.SECRETS,
    ConfigValueType.STRING,
    required=False,
)
@project_config(
    MONITORING_URL_SETTING,
    "Monitoring endpoint URL for the results: optional, a String such as http://host:8088/v1/sandbox-results",
    ConfigCategory.VARIABLES,
    ConfigValueType.STRING,
    required=False,
)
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
        from ..adapters.onnx_tabular import OnnxVariant, quantize_int8
        from ..core.quality import TaskQuality
        from ..core.run import measure_variants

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

        country, region, zone, token, notes = self._checked_settings()
        intensity = resolve_intensity(
            user_value=config.carbon_intensity_g_per_kwh or self._number_setting(INTENSITY_SETTING),
            api_token=token,
            zone=zone,
        )
        settings = TrackerSettings(
            country_iso_code=(config.country_iso_code or country or DEFAULT_COUNTRY).upper(),
            region=region,
            tracking_mode=config.tracking_mode.value,
            pue=self._number_setting(PUE_SETTING) or 1.0,
            carbon_intensity_g_per_kwh=intensity.forced_g_per_kwh,
            cpu_power_watts=self._number_setting(CPU_POWER_SETTING),
        )
        self.logger.info("Carbon intensity source: %s, tracker settings: %s", intensity.source.value, settings)

        variants = [OnnxVariant("fp32", model, features, config.batch_size)]
        if config.compare_int8:
            try:
                variants.append(OnnxVariant("int8", quantize_int8(model), features, config.batch_size))
            except Exception:
                self.logger.exception("INT8 quantization failed; only the original model is measured")

        def on_pass(index: int, variant: str, passes: int, elapsed: float) -> None:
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

        def on_measured(index: int, result: VariantOutput) -> None:
            measurement = result.measurement
            variant = measurement.variant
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

        # Scored after measuring, outside the tracker
        quality = [TaskQuality(y_true, config.task_type)] if y_true is not None else []

        # build() creates each session and its feeds before the tracker starts
        output = EvaluationOutput(intensity=intensity, config=config, settings=settings, notes=notes)
        try:
            output.variants = measure_variants(
                variants,
                settings,
                warmup_runs=config.warmup_runs,
                repetitions=config.repetitions,
                min_duration_s=config.min_duration_seconds,
                contention_threshold_pct=config.contention_threshold_pct,
                on_pass=on_pass,
                quality=quality,
                on_measured=on_measured,
            )
        except ValueError as e:
            label = next((c for c in df.columns if str(c).strip().lower() in LABEL_COLUMNS), None)
            if target is None and label is not None and "don't match" in str(e):
                raise ValueError(
                    f"{e} No target column is set, but the dataset has a column named '{label}', which was fed "
                    f"to the model as a feature. Set Target Column to '{label}'."
                ) from e
            raise

        self._export_to_monitoring(output, config, model, df)
        self._upload_reports(output)
        return output

    def _export_to_monitoring(self, output: EvaluationOutput, config: ConfigForm, model: OnnxModel, df) -> None:
        """Send one event per variant to the project's monitoring endpoint, if one is set. Never fails the run."""
        url = (self.get_project_setting(MONITORING_URL_SETTING) or "").strip()
        if not config.send_to_monitoring or not url:
            return
        if not url.startswith(("http://", "https://")):
            output.notes.append(f"Monitoring endpoint '{url[:60]}' is not an http(s) URL; nothing was sent.")
            return
        import uuid
        from importlib.metadata import PackageNotFoundError, version

        import pandas as pd

        from ..core.export import build_events, fingerprint, send_events

        try:
            plugin_version = version(PACKAGE_NAME)
        except PackageNotFoundError:
            plugin_version = "unknown"
        run_id = str(uuid.uuid4())
        rows, columns = df.shape
        dataset = config.dataset_name or fingerprint(
            f"table-{rows}x{columns}", pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
        )
        events = build_events(
            output,
            run_id=run_id,
            model=config.model_name or fingerprint("onnx", model.content),
            dataset=dataset,
            version=plugin_version,
        )
        result = send_events(events, url, self.get_secret(MONITORING_KEY_SECRET))
        if result.failed:
            output.export_note = (
                f"{result.failed} of {len(events)} events could not be sent to {url} ({result.first_error}); "
                f"the results here are complete. Run ID {run_id}."
            )
        else:
            output.export_note = f"sent {result.sent} events to {url}, one per variant. Run ID {run_id}."
        # What was sent and what happened, for audit; the API key is never part of it
        record = {
            "url": url,
            "run_id": run_id,
            "sent": result.sent,
            "failed": result.failed,
            "results": result.results,
            "events": events,
        }
        self.upload_artifact("monitoring_export.json", json.dumps(record, indent=2).encode())

    def _checked_settings(self) -> tuple[str | None, str | None, str | None, str | None, list[str]]:
        """Country, region, Electricity Maps zone and token from the project, with impossible values dropped.

        A project setting dropdown can point at any value of the right type, e.g. the monitoring URL picked as
        the country. Such values are ignored with a note in the report, and a secret is never sent to a service
        it wasn't meant for.
        """
        notes = []

        def shown(value: object) -> str:
            text = str(value)
            return text if len(text) <= 60 else text[:57] + "..."

        country = (self.get_project_setting(COUNTRY_SETTING) or "").strip() or None
        if country is not None and not (len(country) == 3 and country.isalpha()):
            notes.append(f"Country '{shown(country)}' is not a 3-letter country code; {DEFAULT_COUNTRY} was used.")
            country = None
        region = (self.get_project_setting(REGION_SETTING) or "").strip() or None
        if region is not None and not REGION_PATTERN.match(region):
            notes.append(f"Region '{shown(region)}' is not a region name; no region was used.")
            region = None
        zone = (self.get_project_setting(ZONE_SETTING) or "").strip() or None
        token = self.get_secret(TOKEN_SECRET)
        if zone is not None and not valid_zone(zone):
            notes.append(
                f"Electricity Maps zone '{shown(zone)}' is not a zone code (e.g. GR); "
                "no live lookup was made and the token was not sent."
            )
            zone = None
        if token and token == self.get_secret(MONITORING_KEY_SECRET):
            notes.append(
                "The Electricity Maps token is the same secret as the monitoring API key, so it was not sent to "
                "Electricity Maps. Check which secret each project setting points to."
            )
            token = None
        for note in notes:
            self.logger.warning("Setting ignored: %s", note)
        return country, region, zone, token, notes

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
        self.upload_artifact("energy_summary.csv", summary_csv(output))
        self.upload_artifact("energy_report.json", report_json(output))

    # ========================== Metrics ==========================

    def get_metrics(self) -> list[str]:
        return list(METRICS)

    def export_metrics(self, evaluation_output: EvaluationOutput) -> list[Measure]:
        return [
            Measure(**{**row, "direction": MetricDirection(row["direction"])})
            for row in measure_rows(evaluation_output, quality_name="Model Quality")
        ]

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
