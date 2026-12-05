"""AISC evaluation plugins that measure the energy and carbon footprint of inference.

The measurement itself comes from the energy-footprint package, imported inside functions only: the AISC
backend imports this package to list the plugins without installing their dependencies.
"""

from .aisc_llm_plugin import LlmEnergyPlugin
from .aisc_plugin import InferenceEnergyPlugin

__all__ = [
    "InferenceEnergyPlugin",
    "LlmEnergyPlugin",
]
