from aisc_plugin_interface import BaseInputProvider

from .adapters.onnx_tabular import OnnxModel, quantize_int8

__all__ = ["OnnxModel", "OnnxModelProvider", "quantize_int8"]


class OnnxModelProvider(BaseInputProvider):
    def _read_data(self, file_content: bytes) -> OnnxModel:
        from onnxruntime import InferenceSession

        # Fail early on invalid models instead of during measurement
        InferenceSession(file_content)
        return OnnxModel(content=file_content)
