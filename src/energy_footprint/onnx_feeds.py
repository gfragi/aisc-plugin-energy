"""Moved to `energy_footprint.adapters.onnx_tabular`; this name stays importable until the end of step 2.

The old module name points to the moved module itself, so patches here reach the real code.
"""

import importlib
import sys

# By full path: `from .core import measure` would give the measure() function core exports
_moved = importlib.import_module("energy_footprint.adapters.onnx_tabular")

sys.modules[__name__] = _moved
