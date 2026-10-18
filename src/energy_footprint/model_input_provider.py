from dataclasses import dataclass
from typing import TYPE_CHECKING

from aisc_plugin_interface import BaseInputProvider

if TYPE_CHECKING:
    from onnxruntime import InferenceSession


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


def quantize_int8(model: OnnxModel) -> OnnxModel:
    """Create a dynamically quantized (INT8 weights) copy of the model."""
    import tempfile
    from pathlib import Path

    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "model_fp32.onnx"
        dst = Path(tmp) / "model_int8.onnx"
        src.write_bytes(model.content)
        quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
        return OnnxModel(content=dst.read_bytes())
