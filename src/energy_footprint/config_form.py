import enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class TaskType(str, enum.Enum):
    AUTO = "auto"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class TrackingMode(str, enum.Enum):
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
    target_feature: str | None = Field(
        default=None,
        title="Target Column",
        description="Ground-truth column. It is excluded from the model inputs and, "
        "when set, model quality is reported next to energy.",
    )
    task_type: TaskType = Field(default=TaskType.AUTO, title="Task Type")
    compare_int8: bool = Field(
        default=True,
        title="Compare with INT8",
        description="Also measure a dynamically quantized (INT8) copy of the model.",
    )
    warmup_runs: int = Field(default=3, ge=0, le=100, title="Warm-up Passes")
    repetitions: int = Field(default=10, ge=1, le=10_000, title="Measured Passes")
    min_duration_seconds: float = Field(
        default=5.0,
        ge=0,
        le=3600,
        title="Minimum Measurement Time (s)",
        description="Passes are repeated until this time is reached; very short runs give unreliable readings.",
    )
    batch_size: int = Field(default=0, ge=0, title="Batch Size", description="0 runs the whole dataset as one batch.")
    contention_threshold_pct: float = Field(
        default=10.0,
        ge=0,
        le=100,
        title="Contention Threshold (%)",
        description="Results are flagged when other work uses more than this share of the machine's CPU. "
        "Raise it on desktops, where idle background load is often 10-25%.",
    )
    tracking_mode: TrackingMode = Field(
        default=TrackingMode.PROCESS,
        title="Tracking Mode",
        description="'process' attributes energy to the evaluation process only; 'machine' counts the whole machine.",
    )
    country_iso_code: str | None = Field(
        default=None,
        title="Country (ISO 3166-1 alpha-3)",
        description="Overrides the project's country for this evaluation, e.g. LUX, GRC, DEU.",
    )
    carbon_intensity_g_per_kwh: float | None = Field(
        default=None,
        gt=0,
        title="Carbon Intensity Override (gCO2eq/kWh)",
        description="Look up your region on https://app.electricitymaps.com to use a precise value.",
    )
    dataset_columns: list[str] = Field(
        default_factory=list,
        title="Dataset Columns",
        description="Filled in from the dataset.",
    )

    @field_validator("target_feature", "country_iso_code", mode="before")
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
