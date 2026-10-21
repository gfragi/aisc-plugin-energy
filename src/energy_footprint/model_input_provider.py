import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aisc_plugin_interface import BaseInputProvider

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

QUANTIZATION_PATH = "onnxruntime/quantization/"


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


class OnnxModelProvider(BaseInputProvider):
    def _read_data(self, file_content: bytes) -> OnnxModel:
        from onnxruntime import InferenceSession

        # Fail early on invalid models instead of during measurement
        InferenceSession(file_content)
        return OnnxModel(content=file_content)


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
