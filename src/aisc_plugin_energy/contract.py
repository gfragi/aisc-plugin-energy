"""What the plugins need before energy-footprint is installed.

The AISC backend imports a plugin package to list it, build its forms and name its metrics, with only
aisc-plugin-interface (and pydantic) installed. So this package imports energy_footprint inside functions
only, and keeps here the few values those backend calls need. They are copies: tests/test_contract_copies.py
checks each one against the energy-footprint version this plugin pins.
"""

import enum
import re

# energy_footprint.core.measures.METRICS, in table order
ONNX_METRIC_NAMES = (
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
    "Idle Baseline Power",
    "CPU Utilization",
    "Background CPU Load",
    "Carbon Intensity",
    "Model Quality",
    "Energy Savings vs FP32",
    "Quality Delta vs FP32",
    "Reliable Measurements",
)

# energy_footprint.core.measures.per_unit_metric_names() for "token", then the extra names for "request"
LLM_METRIC_NAMES = (
    "Energy Consumed",
    "Energy per Token",
    "Gross Energy Consumed",
    "Gross Energy per Token",
    "CO2 Emissions",
    "Emissions per Token",
    "Mean Latency",
    "P95 Latency",
    "Throughput",
    "Requests",
    "Output Tokens",
    "Input Tokens",
    "Average Power",
    "Idle Baseline Power",
    "Background CPU Load",
    "Carbon Intensity",
    "Reliable Measurements",
    "Energy per Request",
    "Gross Energy per Request",
    "Emissions per Request",
)


class TaskType(str, enum.Enum):
    """energy_footprint.core.quality.TaskType: the values saved in AISC configs."""

    AUTO = "auto"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


# energy_footprint.adapters.openai_chat.DEFAULT_TEMPLATE
DEFAULT_TEMPLATE = "{{prompt}}"

# energy_footprint.core.carbon.ZONE_PATTERN: Electricity Maps zone codes, e.g. GR, DE, US-CAL-CISO, IT-NO
ZONE_PATTERN = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{1,12}){0,3}$")


def valid_zone(zone: str | None) -> bool:
    return bool(zone) and bool(ZONE_PATTERN.match(zone.strip()))
