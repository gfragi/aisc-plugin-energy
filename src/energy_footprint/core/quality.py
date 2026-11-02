"""Model quality next to energy, so efficiency gains can be weighed against quality loss.

A quality metric has a `name` and a `score(workload)` that runs after measuring, outside the tracker.
Optional attributes: `higher_is_better` (default True) and `negligible`, the change small enough to
ignore (default 0.01). Built in: accuracy and R² (`TaskQuality`, `Accuracy`, `R2`); any other metric is a
`MetricFunction(name, fn)` or a class with the same attributes.
"""

import enum
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

DEFAULT_NEGLIGIBLE = 0.01


class TaskType(str, enum.Enum):
    AUTO = "auto"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


@dataclass(frozen=True, slots=True)
class QualityResult:
    task: TaskType | None  # None for metrics other than accuracy / R²
    metric: str
    score: float
    higher_is_better: bool = True
    negligible: float = DEFAULT_NEGLIGIBLE


@runtime_checkable
class QualityMetric(Protocol):
    name: str  # "Accuracy", "R²", "FNMR@FMR=1e-4", "Rank-1"

    def score(self, workload: Any) -> float:
        """The metric for one variant's workload; runs after measuring, outside the tracker."""


def quality_result(metric: QualityMetric, workload: Any) -> QualityResult:
    """Score a metric on a workload, with its optional attributes or their defaults."""
    return QualityResult(
        task=getattr(metric, "task", None),
        metric=metric.name,
        score=float(metric.score(workload)),
        higher_is_better=getattr(metric, "higher_is_better", True),
        negligible=getattr(metric, "negligible", DEFAULT_NEGLIGIBLE),
    )


def infer_task(y_true: "np.ndarray") -> TaskType:
    """Float targets with non-integer values or many distinct values are treated as regression."""
    import numpy as np

    if y_true.dtype.kind != "f":
        return TaskType.CLASSIFICATION
    values = y_true[~np.isnan(y_true)]
    if not np.all(np.mod(values, 1) == 0) or len(np.unique(values)) > 20:
        return TaskType.REGRESSION
    return TaskType.CLASSIFICATION


def _to_labels(y_pred: "np.ndarray") -> "np.ndarray":
    import numpy as np

    if y_pred.ndim == 2 and y_pred.shape[1] > 1:
        return np.argmax(y_pred, axis=1)
    y_pred = y_pred.reshape(-1)
    if y_pred.dtype.kind == "f" and np.all((y_pred >= 0) & (y_pred <= 1)) and not np.all(np.mod(y_pred, 1) == 0):
        return (y_pred >= 0.5).astype(np.int64)
    return y_pred


def compute_quality(y_true: "np.ndarray", y_pred: "np.ndarray", task: TaskType) -> QualityResult:
    import numpy as np
    from sklearn.metrics import accuracy_score, r2_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if task == TaskType.AUTO:
        task = infer_task(y_true)

    if task == TaskType.REGRESSION:
        return QualityResult(task, "R²", float(r2_score(y_true.astype(float), y_pred.reshape(-1).astype(float))))

    labels = _to_labels(y_pred)
    if y_true.dtype.kind in "OUS" or labels.dtype.kind in "OUS":
        y_true, labels = y_true.astype(str), labels.astype(str)
    else:
        y_true, labels = y_true.astype(float), labels.astype(float)
    return QualityResult(task, "Accuracy", float(accuracy_score(y_true, labels)))


class TaskQuality:
    """Accuracy (classification) or R² (regression) of `workload.predict()` against `y_true`.

    With `TaskType.AUTO` the task is inferred from `y_true`, as `compute_quality` does.
    """

    higher_is_better = True
    negligible = DEFAULT_NEGLIGIBLE

    def __init__(self, y_true: Any, task: TaskType = TaskType.AUTO):
        import numpy as np

        self.y_true = np.asarray(y_true)
        self.task = infer_task(self.y_true) if task == TaskType.AUTO else task
        self.name = "R²" if self.task == TaskType.REGRESSION else "Accuracy"

    def score(self, workload: Any) -> float:
        return compute_quality(self.y_true, workload.predict(), self.task).score


class Accuracy(TaskQuality):
    def __init__(self, y_true: Any):
        super().__init__(y_true, TaskType.CLASSIFICATION)


class R2(TaskQuality):
    def __init__(self, y_true: Any):
        super().__init__(y_true, TaskType.REGRESSION)


class MetricFunction:
    """Any `fn(workload) -> float` as a named metric, e.g. a pilot's own evaluation code."""

    def __init__(
        self,
        name: str,
        fn: Callable[[Any], float],
        *,
        higher_is_better: bool = True,
        negligible: float = DEFAULT_NEGLIGIBLE,
    ):
        self.name = name
        self.fn = fn
        self.higher_is_better = higher_is_better
        self.negligible = negligible

    def score(self, workload: Any) -> float:
        return float(self.fn(workload))
