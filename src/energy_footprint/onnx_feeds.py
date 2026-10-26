"""Mapping of tabular data onto ONNX model inputs."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from onnxruntime import InferenceSession, NodeArg


type Feeds = dict[str, "np.ndarray"]


def _numpy_dtype(onnx_type: str) -> Any:
    import numpy as np

    mapping = {
        "tensor(float)": np.float32,
        "tensor(double)": np.float64,
        "tensor(float16)": np.float16,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(int8)": np.int8,
        "tensor(uint8)": np.uint8,
        "tensor(bool)": np.bool_,
        "tensor(string)": np.object_,
    }
    if onnx_type not in mapping:
        raise ValueError(f"Unsupported ONNX input type '{onnx_type}'")
    return mapping[onnx_type]


def _cast(values: "np.ndarray", onnx_type: str) -> "np.ndarray":
    dtype = _numpy_dtype(onnx_type)
    if onnx_type == "tensor(string)":
        return values.astype(str).astype(object)
    return values.astype(dtype)


def _is_matrix_input(node: "NodeArg", n_columns: int) -> bool:
    """A single 2-D input that takes all feature columns at once (e.g. skl2onnx FloatTensorType([None, n]))."""
    shape = node.shape or []
    if len(shape) != 2:
        return False
    width = shape[1]
    return not isinstance(width, int) or width == n_columns


MISMATCH_HINT = (
    "Check that the model was trained on this dataset's columns, and that the target column is set "
    "when the dataset contains one."
)


def _preview(names: Any, limit: int = 6) -> str:
    """Comma-separated names, shortened for long column lists."""
    names = [str(n) for n in names]
    if len(names) <= limit:
        return ", ".join(names)
    return f"{', '.join(names[: limit - 1])}, … {names[-1]} ({len(names)} total)"


def build_feeds(session: "InferenceSession", features: "pd.DataFrame") -> Feeds:
    """Build the ONNX feed dict for a DataFrame of feature columns.

    Supports both layouts used by exported tabular models:
    - one 2-D tensor input that receives every feature column, and
    - one input per column (skl2onnx pipelines with named inputs). Column names
      are matched exactly, then with '-' / ' ' replaced by '_' since ONNX input
      names cannot contain them.
    """
    inputs = session.get_inputs()
    n_columns = len(features.columns)

    if len(inputs) == 1 and inputs[0].name not in features.columns:
        node = inputs[0]
        if not _is_matrix_input(node, n_columns):
            shape = node.shape or []
            expected = f"{shape[1]} features (shape {shape})" if len(shape) == 2 else f"a tensor of shape {shape}"
            raise ValueError(
                f"The model and dataset don't match: model input '{node.name}' expects {expected}, "
                f"but the dataset has {n_columns} feature columns "
                f"({_preview(features.columns)}; target excluded). {MISMATCH_HINT}"
            )
        return {node.name: _cast(features.to_numpy(), node.type)}

    column_by_name: dict[str, Any] = {}
    for column in features.columns:
        column_by_name.setdefault(str(column), column)
        column_by_name.setdefault(str(column).replace("-", "_"), column)
        column_by_name.setdefault(str(column).replace(" ", "_"), column)

    feeds: Feeds = {}
    missing: list[str] = []
    for node in inputs:
        column = column_by_name.get(node.name)
        if column is None:
            missing.append(node.name)
            continue
        feeds[node.name] = _cast(features[column].to_numpy().reshape(-1, 1), node.type)

    if missing:
        raise ValueError(
            f"The model and dataset don't match: the dataset has no column for model input(s) "
            f"{_preview(missing)}. Dataset columns: {_preview(features.columns)}. {MISMATCH_HINT}"
        )
    return feeds


def slice_feeds(feeds: Feeds, rows: slice) -> Feeds:
    return {name: values[rows] for name, values in feeds.items()}


def batch_slices(n_rows: int, batch_size: int) -> list[slice]:
    """Row slices for batched inference; batch_size <= 0 means a single batch."""
    if batch_size <= 0 or batch_size >= n_rows:
        return [slice(0, n_rows)]
    return [slice(start, min(start + batch_size, n_rows)) for start in range(0, n_rows, batch_size)]
