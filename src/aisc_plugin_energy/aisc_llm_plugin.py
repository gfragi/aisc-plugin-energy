"""The AISC plugin for LLMs: energy and CO2 per output token (or request) of a model behind an OpenAI-compatible
endpoint, read with CodeCarbon when it runs on the same machine, estimated when it runs elsewhere.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    ChartType,
    InputType,
    Measure,
    MetricDirection,
    MetricVisualization,
    TaskProgress,
    evaluation_input,
)
from pydantic import ValidationError

from .aisc_inputs import DataFrameProvider
from .aisc_llm_form import LLM_FORM_UI_SCHEMA, LlmConfigForm, Location
from .aisc_settings import (
    CPU_POWER_SETTING,
    DEFAULT_COUNTRY,
    INTENSITY_SETTING,
    PUE_SETTING,
    ProjectSettingsMixin,
    project_settings,
)
from .contract import LLM_METRIC_NAMES

if TYPE_CHECKING:
    from energy_footprint.core.result import EvaluationOutput

LLM_INPUT = "llm"
PROMPTS_INPUT = "prompts"

CHART_GUIDE = [
    "## Reading the charts",
    "",
    (
        "- **Background CPU Load** (same machine only): check first. It is the machine's CPU use before "
        "measuring, with no requests; above the threshold, the other results are unreliable."
    ),
    (
        "- **Energy / Emissions per Token (or Request)**: the figure to compare models with (lower is better). "
        "For a remote endpoint it is an estimate, labelled `estimated-per-token` in *measurement_mode*."
    ),
    "- **Latency per Request**: time for one answer, including the network for a remote endpoint.",
    "- **Throughput**: output tokens (or requests) per second of request time (higher is better).",
    "",
    "Chart axes don't always start at zero, so check the values, not just the bar heights.",
]


@project_settings
@evaluation_input(name=LLM_INPUT, label="LLM (OpenAI-compatible endpoint)", input_type=InputType.LLM)
@evaluation_input(
    name=PROMPTS_INPUT,
    label="Prompts (optional; built-in prompts without it)",
    input_provider_class=DataFrameProvider,
    input_type=InputType.DATASET,
    required=False,
)
class LlmEnergyPlugin(ProjectSettingsMixin, BaseEvaluationPlugin[LlmConfigForm]):
    plugin_name = "LLM Energy & Carbon Footprint"
    ui_icon = "eco"
    form_ui_schema = LLM_FORM_UI_SCHEMA
    description = """
        Sends prompts to an LLM behind an OpenAI-compatible endpoint (OpenAI, vLLM, Ollama, llama.cpp, ...)
        and reports energy and CO2 emissions per output token (or per request), with latency, throughput
        and token counts.

        **Measured or estimated: you choose with *Where the Model Runs*.**
        - `remote` (default): the model runs elsewhere, so its energy can't be measured here. It is
          **estimated** per token from the model's size with the [EcoLogits](https://ecologits.ai) method,
          and every value says so (`measurement_mode = estimated-per-token`). Latency and tokens are measured.
        - `same_machine`: the endpoint runs on the machine of the AISC eval worker, for example an Ollama
          container next to it. Energy is read with [CodeCarbon](https://codecarbon.io): the CPU package
          (RAPL counters, or estimated from TDP when the host has none) + RAM (always estimated), after reading
          the idle machine for a few seconds. It is reported above idle and gross (idle included), and
          `measurement_mode` says whether anything was measured (`measured-rapl`) or estimated
          (`estimated-tdp`, e.g. on Docker Desktop). On Docker Desktop (macOS, Windows), a model served on
          the computer itself is outside the worker's VM and can't be measured: choose `remote` for it.

        **How to fill in this page**

        1. **LLM**: pick the project's LLM component and a model. Add one under the AI System's settings
           (*LLM (OpenAI-compatible endpoint)*): its URL, e.g. `http://ollama:11434/v1`, and the project
           Secret that holds its API key, if it needs one. The key is never shown or stored by this plugin.
        2. **Prompts** (optional): a CSV or Parquet dataset; *Prompt Template* uses its columns as
           `{{column}}`, like the LLM Evaluation plugin. Without it, 20 built-in generic prompts are used.
        3. **Project Configuration**: the same optional settings as the Inference Energy plugin (country,
           carbon intensity, monitoring endpoint, ...). Leave them empty for the defaults.
        4. **Evaluation Settings**: for a remote model, check *Model Size* (read from the model name when it
           states it, e.g. `llama3.2:3b`).

        **What it means.** Open `results_interpretation.md` under *Artifacts*: it starts with
        "Estimated, not measured" for a remote model and lists every input of the estimate.
        Pair it with the LLM Evaluation plugin, on the same prompts, for answer quality.
    """

    # ========================== Evaluation ==========================

    def evaluate(self, config_data: dict) -> EvaluationOutput:
        # energy-footprint is imported here, not at module level: AISC lists the plugin without it installed
        from energy_footprint.adapters.openai_chat import ChatEndpoint, ChatVariant, render_prompts
        from energy_footprint.core.carbon import resolve_intensity
        from energy_footprint.core.export import fingerprint
        from energy_footprint.core.measure import TrackerSettings
        from energy_footprint.core.measures import idle_reached_text
        from energy_footprint.core.report import report_json, summary_csv
        from energy_footprint.core.result import EvaluationOutput, VariantOutput

        config = self.validate_config_form_data(config_data)
        llm = self.get_llm_config(LLM_INPUT)
        if llm is None or not llm.endpoint_url.strip():
            raise ValueError("An LLM component with an endpoint URL is required")
        url = llm.endpoint_url.strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"The LLM endpoint '{url[:60]}' is not an http(s) URL")
        model_name = (llm.model or "").strip()
        if not model_name:
            raise ValueError("Pick the model to evaluate in the LLM input")
        api_key = self.get_secret(llm.secret_key) if llm.secret_key else None
        if llm.secret_key and api_key is None:
            self.logger.warning("The LLM component's secret '%s' is not set; sending no API key", llm.secret_key)
        llm_secret = {"the LLM endpoint's API key": api_key}

        df = self.get_input_data(PROMPTS_INPUT)
        if df is not None and df.empty:
            raise ValueError("The prompts dataset is empty")
        rows = df.to_dict("records") if df is not None else None
        prompts = render_prompts(config.prompt_template, rows)

        country, region, zone, token, notes = self._checked_settings(other_secrets=llm_secret)
        intensity = resolve_intensity(
            user_value=config.carbon_intensity_g_per_kwh or self._number_setting(INTENSITY_SETTING),
            api_token=token,
            zone=zone,
        )
        remote = config.location == Location.REMOTE
        estimate_pue = None
        if remote:
            from energy_footprint.core.estimate import DEFAULT_ESTIMATE_PUE

            estimate_pue = DEFAULT_ESTIMATE_PUE
        settings = TrackerSettings(
            country_iso_code=(config.country_iso_code or country or DEFAULT_COUNTRY).upper(),
            region=region,
            tracking_mode="machine",
            pue=estimate_pue or self._number_setting(PUE_SETTING) or 1.0,
            carbon_intensity_g_per_kwh=intensity.forced_g_per_kwh,
            cpu_power_watts=self._number_setting(CPU_POWER_SETTING),
        )
        self.logger.info(
            "LLM %s at %s, %s; %d prompts; carbon intensity source: %s",
            model_name,
            url,
            "estimated (remote)" if remote else "CodeCarbon on this machine (see measurement_mode)",
            len(prompts),
            intensity.source.value,
        )

        endpoint = ChatEndpoint(
            url,
            api_key,
            model_name,
            timeout_s=config.request_timeout_seconds,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
        )
        workload = ChatVariant(model_name, endpoint, prompts, config.functional_unit.value).build()
        expected = config.warmup_requests + len(prompts) * config.repetitions

        def on_request(done: int) -> None:
            self.report_progress(
                TaskProgress(
                    progress=min(done / expected, 0.99),
                    extra={"desc": f"Request {done} of about {expected}", "variant": model_name},
                )
            )

        workload.on_request = on_request
        # Warm-up requests (not passes): the first prompts, cycled if there are fewer of them
        workload.prepare()
        for i in range(config.warmup_requests):
            workload.run(prompts[i % len(prompts)])

        if remote:
            measurement = self._estimate(workload, config, model_name, settings, intensity, estimate_pue)
        else:
            measurement = self._measure(workload, config, model_name, settings)
        if measurement.idle_reached_run:
            self.logger.warning("%s: unreliable: %s.", model_name, idle_reached_text(measurement))
        if measurement.busy_background:
            self.logger.warning(
                "%s: the machine already used %.0f%% of its CPU before measuring (threshold %.0f%%), so "
                "the CPU package + RAM energy includes other work and is marked unreliable.",
                model_name,
                measurement.background_cpu_pct,
                measurement.contention_threshold_pct,
            )
        details = workload.totals(skip=config.warmup_requests)
        self.logger.info(
            "%s: %d requests, %d output tokens, %.6f kWh (%s)",
            model_name,
            details["requests"],
            details["output_tokens"],
            measurement.energy_kwh,
            measurement.measurement_mode,
        )
        output = EvaluationOutput(
            intensity=intensity,
            variants=[VariantOutput(measurement, details=details)],
            config=config,
            settings=settings,
            notes=notes,
        )
        kind = "prompts" if df is not None else "builtin-prompts"
        self._send_to_monitoring(
            output,
            enabled=config.send_to_monitoring,
            model=lambda: model_name,
            dataset=lambda: config.dataset_name or fingerprint(f"{kind}-{len(prompts)}", "\n".join(prompts).encode()),
            other_secrets=llm_secret,
        )
        self.upload_artifact("results_interpretation.md", self._interpretation(output).encode())
        self.upload_artifact("energy_summary.csv", summary_csv(output))
        self.upload_artifact("energy_report.json", report_json(output))
        return output

    def _estimate(self, workload, config: LlmConfigForm, model_name: str, settings, intensity, pue: float):
        from energy_footprint.adapters.openai_chat import guess_params_b
        from energy_footprint.core.carbon import country_average_g_per_kwh
        from energy_footprint.core.estimate import BATCH_SIZE, estimate, gpus_needed, llm_energy_wh

        def tokens() -> int:
            return workload.last_reply.output_tokens if workload.last_reply is not None else 0

        if config.wh_per_1000_tokens is not None:
            wh_per_token = config.wh_per_1000_tokens / 1000

            def energy_wh(units: int, latency_s: float) -> float:
                return tokens() * wh_per_token

            basis = {
                "description": f"Your figure of {config.wh_per_1000_tokens:g} Wh per 1000 output tokens.",
                "method": "user-wh-per-1000-tokens",
                "wh_per_1000_tokens": config.wh_per_1000_tokens,
            }
        else:
            size = config.model_size_b_params
            source = "set in the form"
            if size is None:
                size = guess_params_b(model_name)
                source = f"read from the model name '{model_name}'"
            if size is None:
                raise ValueError(
                    f"The size of '{model_name}' can't be read from its name. Set Model Size (billion parameters) "
                    "in the evaluation settings, or Energy per 1000 Output Tokens if you have a figure."
                )
            gpus = gpus_needed(size)

            def energy_wh(units: int, latency_s: float) -> float:
                return llm_energy_wh(size, tokens(), latency_s, pue=pue)

            basis = {
                "description": (
                    f"EcoLogits LLM inference model (https://ecologits.ai): per request, the GPU energy for its "
                    f"output tokens on {gpus} NVIDIA H100 80GB GPU{'s' if gpus > 1 else ''} for a {size:g}B-parameter "
                    f"model, plus the server's share over the generation time, times PUE {pue:g}."
                ),
                "method": "ecologits",
                "model_size_b_params": size,
                "model_size_source": source,
                "gpus": gpus,
                "gpu": "NVIDIA H100 80GB",
                "batch_size": BATCH_SIZE,
                "pue": pue,
            }
        intensity_value = (
            intensity.forced_g_per_kwh
            if intensity.forced_g_per_kwh is not None
            else country_average_g_per_kwh(settings.country_iso_code, settings.region)
        )
        return estimate(
            workload,
            variant=model_name,
            energy_wh=energy_wh,
            intensity_g_per_kwh=intensity_value,
            basis=basis,
            warmup_runs=0,
            repetitions=config.repetitions,
            min_duration_s=0.0,
            contention_threshold_pct=config.contention_threshold_pct,
        )

    def _measure(self, workload, config: LlmConfigForm, model_name: str, settings):
        from energy_footprint.core.measure import idle_baseline, measure

        # After the warm-up requests, so progress doesn't go back
        done = config.warmup_requests / (config.warmup_requests + len(workload.prompts) * config.repetitions)
        self.report_progress(TaskProgress(progress=done, extra={"desc": "Reading the idle machine"}))
        baseline = idle_baseline(settings, config.idle_baseline_seconds)
        self.logger.info(
            "Idle baseline: %.0f%% CPU, %.1f W over %.1f s",
            baseline.machine_cpu_pct,
            baseline.power_w,
            baseline.duration_s,
        )
        return measure(
            workload,
            settings,
            variant=model_name,
            warmup_runs=0,
            repetitions=config.repetitions,
            min_duration_s=config.min_duration_seconds,
            contention_threshold_pct=config.contention_threshold_pct,
            background_from=baseline,
            idle=baseline,
        )

    @staticmethod
    def _interpretation(output: EvaluationOutput) -> str:
        from energy_footprint.core.report import interpret

        return interpret(output, charts=False) + "\n" + "\n".join(CHART_GUIDE) + "\n"

    # ========================== Metrics ==========================

    def get_metrics(self) -> list[str]:
        return list(LLM_METRIC_NAMES)

    def export_metrics(self, evaluation_output: EvaluationOutput) -> list[Measure]:
        from energy_footprint.core.measures import per_unit_measure_rows

        return [
            Measure(**{**row, "direction": MetricDirection(row["direction"])})
            for row in per_unit_measure_rows(evaluation_output)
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
            config = LlmConfigForm()
        unit = config.functional_unit.value
        per = unit.capitalize()
        estimated = config.location == Location.REMOTE
        label = " - estimated" if estimated else ""
        visualizations = []
        if not estimated:
            visualizations.append(
                bars(
                    ["Background CPU Load"],
                    "Background CPU Load (%) - check first",
                    f"The machine's CPU use before measuring, with no requests. Above "
                    f"{config.contention_threshold_pct:.0f}% the energy results are unreliable.",
                )
            )
        visualizations += [
            bars([f"Energy per {per}"], f"Energy per {per} (J){label}", "Lower is better"),
            bars([f"Emissions per {per}"], f"Emissions per {per} (µg CO2eq){label}", "Lower is better"),
            bars(["Mean Latency", "P95 Latency"], "Latency per Request (s)", "Lower is better"),
            bars(["Throughput"], f"Throughput ({unit}s/s)", "Higher is better"),
            MetricVisualization(chart_type=ChartType.TABLE, metrics=self.get_metrics(), title="All Metrics"),
        ]
        return visualizations
