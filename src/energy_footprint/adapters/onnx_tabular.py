"""Tabular ONNX models as workloads: feeds and batching, the INT8 copy, and FP32/INT8 variants.

One unit is one predicted row ("inference"). onnxruntime is imported inside functions, because the AISC
backend imports the package without it.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from onnxruntime import InferenceSession, NodeArg

QUANTIZATION_PATH = "onnxruntime/quantization/"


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


# ---------------------------------------------------------------- the model and its INT8 copy


@dataclass(frozen=True, slots=True)
class OnnxModel:
    """Raw ONNX model bytes.

    The bytes are kept (instead of only an InferenceSession) so that derived
    variants, such as a dynamically quantized INT8 copy, can be created from them.
    """

    content: bytes

    def session(self) -> "InferenceSession":
        from onnxruntime import InferenceSession

        return InferenceSession(self.content)


@contextmanager
def _quiet_quantizer() -> Iterator[None]:
    """Drop onnxruntime's quantization notices for the duration of the block.

    The quantizer logs advice ("consider pre-processing", "parameters not specified")
    directly on the root logger, so there is no named logger to silence; this filters
    root records coming from the quantization package only.
    """

    def is_not_quantizer(record: logging.LogRecord) -> bool:
        return QUANTIZATION_PATH not in record.pathname.replace("\\", "/")

    logging.root.addFilter(is_not_quantizer)
    try:
        yield
    finally:
        logging.root.removeFilter(is_not_quantizer)


def quantize_int8(model: OnnxModel) -> OnnxModel:
    """Create a dynamically quantized (INT8 weights) copy of the model."""
    import tempfile
    from pathlib import Path

    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory() as tmp, _quiet_quantizer():
        src = Path(tmp) / "model_fp32.onnx"
        dst = Path(tmp) / "model_int8.onnx"
        src.write_bytes(model.content)
        quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
        return OnnxModel(content=dst.read_bytes())


# ---------------------------------------------------------------- workload and variants


class OnnxWorkload:
    """Runs an ONNX session over the dataset's rows, in batches; one unit = one predicted row."""

    unit = "inference"

    def __init__(self, session: "InferenceSession", feeds: Feeds, n_rows: int, batch_size: int = 0):
        self.session = session
        self.feeds = feeds
        self.n_rows = n_rows
        self.batch_size = batch_size
        self._output_names = [session.get_outputs()[0].name]

    def prepare(self) -> None:
        pass

    def batches(self) -> list[tuple[Feeds, int]]:
        return [
            (slice_feeds(self.feeds, rows), rows.stop - rows.start)
            for rows in batch_slices(self.n_rows, self.batch_size)
        ]

    def run(self, batch: tuple[Feeds, int]) -> int:
        feeds, rows = batch
        self.session.run(self._output_names, feeds)
        return rows

    def predict(self) -> "np.ndarray":
        """The model's first output for every row, for scoring quality outside the measurement."""
        return self.session.run(self._output_names, self.feeds)[0]


class OnnxVariant:
    """An ONNX model to measure over a dataset's feature columns, e.g. "fp32" or its "int8" copy."""

    def __init__(self, name: str, model: OnnxModel, features: "pd.DataFrame", batch_size: int = 0):
        self.name = name
        self.model = model
        self.features = features
        self.batch_size = batch_size

    def build(self) -> OnnxWorkload:
        session = self.model.session()
        return OnnxWorkload(session, build_feeds(session, self.features), len(self.features), self.batch_size)
