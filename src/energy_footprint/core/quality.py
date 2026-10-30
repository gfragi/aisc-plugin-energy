"""Model quality next to energy, so efficiency gains can be weighed against accuracy loss."""

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class TaskType(str, enum.Enum):
    AUTO = "auto"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


@dataclass(frozen=True, slots=True)
class QualityResult:
    task: TaskType
    metric: str
    score: float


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
