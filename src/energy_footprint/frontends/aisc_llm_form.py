"""Pydantic config model behind the LLM plugin's evaluation form."""

import enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..adapters.openai_chat import DEFAULT_TEMPLATE

__all__ = ["LLM_FORM_UI_SCHEMA", "FunctionalUnit", "LlmConfigForm", "Location"]


class Location(str, enum.Enum):
    REMOTE = "remote"
    SAME_MACHINE = "same_machine"


class FunctionalUnit(str, enum.Enum):
    TOKEN = "token"
    REQUEST = "request"


LLM_FORM_UI_SCHEMA: dict[str, dict[str, Any]] = {
    "prompt_template": {"ui:widget": "textarea", "ui:options": {"rows": 4}},
    "model_size_b_params": {"ui:placeholder": "Leave empty to read it from the model name, e.g. llama3.2:3b"},
    "wh_per_1000_tokens": {"ui:placeholder": "Leave empty to use the EcoLogits estimate"},
    "carbon_intensity_g_per_kwh": {
        "ui:placeholder": "Leave empty to use the project setting or the country average",
    },
    "country_iso_code": {
        "ui:placeholder": "Leave empty to use the project setting (default LUX)",
    },
}


class LlmConfigForm(BaseModel):
    # Shown as the form heading in AISC (the class name otherwise)
    model_config = ConfigDict(title="Evaluation Settings")

    location: Location = Field(
        default=Location.REMOTE,
        title="Where the Model Runs",
        description="'remote' (default): the endpoint runs elsewhere, so energy is ESTIMATED per token from the "
        "model size (EcoLogits method) and labelled as an estimate; latency and tokens are measured. "
        "'same_machine': the endpoint runs on the same machine as the AISC eval worker, e.g. an Ollama "
        "container next to it, so energy is read with CodeCarbon: CPU package (RAPL, or estimated from TDP without "
        "hardware counters) + RAM (estimated), reported above idle and gross. On Docker Desktop (macOS, Windows) "
        "a model served on the computer itself, e.g. via host.docker.internal, is outside the worker's VM and "
        "can't be measured: choose 'remote' for it.",
    )
    prompt_template: str = Field(
        default=DEFAULT_TEMPLATE,
        min_length=1,
        title="Prompt Template",
        description="Each request's prompt. {{column}} is replaced by that column of each row of the prompts "
        "dataset, the same format as the LLM Evaluation plugin. Without a prompts dataset, 20 built-in "
        "generic prompts fill {{prompt}}.",
    )
    max_tokens: int = Field(
        default=256,
        ge=1,
        le=32_768,
        title="Max Output Tokens",
        description="Upper limit on each answer's length. Energy per request grows with it; energy per token "
        "much less. Match how the model will be used.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0,
        le=2,
        title="Temperature",
        description="0 gives the most repeatable answers and token counts, which makes runs comparable.",
    )
    functional_unit: FunctionalUnit = Field(
        default=FunctionalUnit.TOKEN,
        title="Report Per",
        description="'token': energy and emissions per output token, the usual unit to compare models. "
        "'request': per answer, closer to what a user experiences.",
    )
    warmup_requests: int = Field(
        default=2,
        ge=0,
        le=100,
        title="Warm-up Requests",
        description="Requests sent before measuring, so model loading and caches aren't counted. 2 is enough "
        "for a model that is already loaded; raise it if the first answers are much slower.",
    )
    repetitions: int = Field(
        default=1,
        ge=1,
        le=1000,
        title="Passes over the Prompts",
        description="How many times every prompt is sent. 1 is usually enough for an estimate; when measuring, "
        "the minimum time below may add passes.",
    )
    min_duration_seconds: float = Field(
        default=30.0,
        ge=0,
        le=3600,
        title="Minimum Measurement Time (s)",
        description="Only for 'same_machine': passes repeat until this time is reached, because energy is "
        "sampled every 0.5 s. 30-60 s for numbers you will report.",
    )
    idle_baseline_seconds: float = Field(
        default=10.0,
        ge=2,
        le=300,
        title="Idle Baseline (s)",
        description="Only for 'same_machine': the machine's CPU use and power are read for this long before "
        "measuring, with no requests. The measurement is marked unreliable when the idle machine is already "
        "busier than the contention threshold, and the report shows how much of the energy is idle draw.",
    )
    contention_threshold_pct: float = Field(
        default=10.0,
        ge=0,
        le=100,
        title="Contention Threshold (%)",
        description="Only for 'same_machine': results are marked unreliable when the machine uses more than "
        "this share of its CPU before measuring, with no requests sent.",
    )
    model_size_b_params: float | None = Field(
        default=None,
        gt=0,
        le=10_000,
        title="Model Size (billion parameters)",
        description="Only for 'remote': the model's size, used by the estimate. Leave empty when the model name "
        "states it (llama3.2:3b, Qwen2.5-7B); the report says when it was read from the name. For a mixture "
        "of experts, give the active parameters per token.",
    )
    wh_per_1000_tokens: float | None = Field(
        default=None,
        gt=0,
        title="Energy per 1000 Output Tokens (Wh), optional",
        description="Only for 'remote': use this figure instead of the EcoLogits estimate, e.g. one your "
        "provider publishes. Leave empty to use the estimate.",
    )
    request_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        le=3600,
        title="Request Timeout (s)",
        description="A request that takes longer fails the evaluation with a clear message.",
    )
    country_iso_code: str | None = Field(
        default=None,
        title="Country (ISO 3166-1 alpha-3)",
        description="Country whose average grid carbon intensity converts energy into CO2, e.g. LUX, GRC, DEU. "
        "For 'remote', use the country of the provider's data centre if you know it. Leave empty to use the "
        "project setting (default LUX). Ignored when a carbon intensity is set.",
    )
    carbon_intensity_g_per_kwh: float | None = Field(
        default=None,
        gt=0,
        title="Carbon Intensity Override (gCO2eq/kWh)",
        description="Grams of CO2eq per kWh of the electricity that powers the model. Overrides the country "
        "average and the project setting.",
    )
    send_to_monitoring: bool = Field(
        default=True,
        title="Send to Monitoring",
        description="Send the results to the monitoring system set in the project settings (Monitoring endpoint "
        "URL and API key). Does nothing when no endpoint is set.",
    )
    dataset_name: str | None = Field(
        default=None,
        title="Prompts Name (for monitoring)",
        description="How the prompts are named in the monitoring system. Leave empty to use their count and a "
        "fingerprint, e.g. prompts-20:91c0e4aa.",
    )

    @field_validator("country_iso_code", "dataset_name", "model_size_b_params", "wh_per_1000_tokens", mode="before")
    @classmethod
    def empty_to_none(cls, value: Any) -> Any:
        return None if value in ("", None) else value

    @field_validator("country_iso_code")
    @classmethod
    def valid_country(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().upper()
        if len(value) != 3 or not value.isalpha():
            raise ValueError("Country must be a 3-letter ISO code, e.g. LUX")
        return value
