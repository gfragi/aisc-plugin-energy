"""How we measure: the measurement method, independent of ONNX and AISC.

Nothing in this package imports onnxruntime or aisc_plugin_interface, and heavy libraries
(numpy, codecarbon, requests, ...) are imported inside functions only.
"""

from .carbon import IntensitySource, ResolvedIntensity, resolve_intensity
from .measure import TrackerSettings, Variant, Workload, measure
from .quality import (
    R2,
    Accuracy,
    MetricFunction,
    QualityMetric,
    QualityResult,
    TaskQuality,
    TaskType,
    compute_quality,
)
from .report import interpret, report_json, summary_csv
from .result import EvaluationOutput, MeasurementResult, VariantOutput
from .run import Comparison, measure_variants

__all__ = [
    "R2",
    "Accuracy",
    "Comparison",
    "EvaluationOutput",
    "IntensitySource",
    "MeasurementResult",
    "MetricFunction",
    "QualityMetric",
    "QualityResult",
    "ResolvedIntensity",
    "TaskQuality",
    "TaskType",
    "TrackerSettings",
    "Variant",
    "VariantOutput",
    "Workload",
    "compute_quality",
    "interpret",
    "measure",
    "measure_variants",
    "report_json",
    "resolve_intensity",
    "summary_csv",
]
