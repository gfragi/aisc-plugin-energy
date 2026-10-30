"""Moved to `energy_footprint.frontends.aisc_inputs`; this name stays importable until the end of step 2.

The old module name points to the moved module itself, so patches here reach the real code.
"""

import importlib
import sys

_moved = importlib.import_module("energy_footprint.frontends.aisc_inputs")
sys.modules[__name__] = _moved
