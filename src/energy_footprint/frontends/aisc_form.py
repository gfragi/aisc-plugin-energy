import enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..core.quality import TaskType

__all__ = ["FORM_UI_SCHEMA", "ConfigForm", "TaskType", "TrackingMode"]


class TrackingMode(str, enum.Enum):
    """CodeCarbon's tracking modes. No longer a form setting: the plugin always measures in machine mode and
    subtracts an idle baseline, so measured and estimated energy share one boundary. Kept for imports."""

    PROCESS = "process"
    MACHINE = "machine"


FORM_UI_SCHEMA: dict[str, dict[str, Any]] = {
    "dataset_columns": {
        "ui:readonly": True,
        "ui:options": {"addable": False, "orderable": False, "removable": False},
    },
    "carbon_intensity_g_per_kwh": {
        "ui:placeholder": "Leave empty to use the project setting or the country average",
    },
    "country_iso_code": {
        "ui:placeholder": "Leave empty to use the project setting (default LUX)",
    },
}


class ConfigForm(BaseModel):
    # Shown as the form heading in AISC (the class name otherwise)
    model_config = ConfigDict(title="Evaluation Settings")

    target_feature: str | None = Field(
        default=None,
        title="Target Column",
        description="The column with the true labels or values. It is removed from the model inputs. "
        "Set it to get model quality and the INT8 quality check; leave it empty if the dataset has no labels. "
        "Load the config from the dataset to pick it from a dropdown.",
    )
    task_type: TaskType = Field(
        default=TaskType.AUTO,
        title="Task Type",
        description="Decides the quality metric: accuracy (classification) or R² (regression). 'auto' picks "
        "classification for text or integer targets and for decimal targets with at most 20 distinct whole "
        "values, otherwise regression. Set it explicitly for an integer regression target, e.g. a price in "
        "whole euros.",
    )
    compare_int8: bool = Field(
        default=True,
        title="Compare with INT8",
        description="Also measure a dynamically quantized (INT8) copy of the model, to see whether "
        "quantization saves energy and what it costs in quality. Turn off to halve the run time when you "
        "only need the original model's footprint.",
    )
    warmup_runs: int = Field(
        default=3,
        ge=0,
        le=100,
        title="Warm-up Passes",
        description="Passes over the dataset before measuring starts, so one-off setup (memory allocation, "
        "caches) isn't counted. 3 is enough for most models; use 5-10 for large models.",
    )
    repetitions: int = Field(
        default=10,
        ge=1,
        le=10_000,
        title="Measured Passes",
        description="Minimum number of measured passes over the dataset. More passes give steadier latency "
        "figures. Usually the minimum time below decides how many passes run; raise this only for slow "
        "models where one pass takes longer than a second.",
    )
    min_duration_seconds: float = Field(
        default=5.0,
        ge=0,
        le=3600,
        title="Minimum Measurement Time (s)",
        description="Passes repeat until both this time and the measured passes are reached. Energy is "
        "sampled every 0.5 s, so short runs give noisy readings. 5 s for a quick check, 30-60 s for numbers "
        "you will report. The run takes about this long per variant (twice with INT8).",
    )
    batch_size: int = Field(
        default=0,
        ge=0,
        title="Batch Size",
        description="Rows per model call. Energy per inference depends strongly on it, so match how the model "
        "will be used: 1 for single real-time requests, e.g. 32-256 for batch scoring. "
        "0 sends the whole dataset in one call (the most efficient case).",
    )
    contention_threshold_pct: float = Field(
        default=10.0,
        ge=0,
        le=100,
        title="Contention Threshold (%)",
        description="Energy and latency results are marked unreliable when other work (other plugins or "
        "evaluations) uses more than this share of the machine's CPU. Keep 10% in AISC; raise it to 20-30% "
        "for local runs on a desktop, where idle background load is often 10-25%.",
    )
    idle_baseline_seconds: float = Field(
        default=10.0,
        ge=2,
        le=300,
        title="Idle Baseline (s)",
        description="The machine's power is read for this long before measuring, with no inference running. "
        "Energy is reported above this idle draw (the existing energy measures) and gross, idle included "
        "(the Gross Energy measures), on every host.",
    )
    country_iso_code: str | None = Field(
        default=None,
        title="Country (ISO 3166-1 alpha-3)",
        description="Country whose average grid carbon intensity converts energy into CO2, e.g. LUX, GRC, DEU. "
        "Use the country where the model will run. Leave empty to use the project setting (default LUX). "
        "Ignored when a carbon intensity is set.",
    )
    carbon_intensity_g_per_kwh: float | None = Field(
        default=None,
        gt=0,
        title="Carbon Intensity Override (gCO2eq/kWh)",
        description="Grams of CO2eq per kWh of your electricity. Overrides the country average and the "
        "project setting. Use it when you know your grid or supplier, e.g. from https://app.electricitymaps.com "
        "(the yearly average for your zone).",
    )
    send_to_monitoring: bool = Field(
        default=True,
        title="Send to Monitoring",
        description="Send the results to the monitoring system set in the project settings (Monitoring endpoint "
        "URL and API key), one event per variant. Does nothing when no endpoint is set.",
    )
    model_name: str | None = Field(
        default=None,
        title="Model Name (for monitoring)",
        description="How the model is named in the monitoring system. Leave empty to use a short fingerprint of "
        "the model file, e.g. onnx:3f9a2c1b.",
    )
    dataset_name: str | None = Field(
        default=None,
        title="Dataset Name (for monitoring)",
        description="How the dataset is named in the monitoring system. Leave empty to use its size and a "
        "fingerprint, e.g. table-500x13:91c0e4aa.",
    )
    dataset_columns: list[str] = Field(
        default_factory=list,
        title="Dataset Columns",
        description="Filled in from the dataset; used for the Target Column dropdown.",
    )

    @field_validator("target_feature", "country_iso_code", "model_name", "dataset_name", mode="before")
    @classmethod
    def empty_to_none(cls, value: Any) -> Any:
        return value or None

    @field_validator("country_iso_code")
    @classmethod
    def valid_country(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().upper()
        if len(value) != 3 or not value.isalpha():
            raise ValueError("Country must be a 3-letter ISO code, e.g. LUX")
        return value
