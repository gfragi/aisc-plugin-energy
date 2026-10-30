"""AISC input providers: the evaluation's uploaded files as a DataFrame and an ONNX model."""

import io
from typing import TYPE_CHECKING

from aisc_plugin_interface import BaseInputProvider

from ..adapters.onnx_tabular import OnnxModel

if TYPE_CHECKING:
    import pandas as pd


class DataFrameProvider(BaseInputProvider):
    def _read_data(self, file_content: bytes) -> "pd.DataFrame":
        import pandas as pd

        file_stream = io.BytesIO(file_content)
        try:
            return pd.read_parquet(file_stream)
        except Exception:  # noqa: BLE001 - any Parquet failure means "try CSV"
            file_stream.seek(0)
            try:
                return pd.read_csv(file_stream)
            except Exception as e:
                raise ValueError("File is neither a valid Parquet nor CSV.") from e


class OnnxModelProvider(BaseInputProvider):
    def _read_data(self, file_content: bytes) -> OnnxModel:
        from onnxruntime import InferenceSession

        # Fail early on invalid models instead of during measurement
        InferenceSession(file_content)
        return OnnxModel(content=file_content)
