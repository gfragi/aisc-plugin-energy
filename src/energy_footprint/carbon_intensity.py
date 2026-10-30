"""Moved to `energy_footprint.core.carbon`; this name stays importable until step 2 of the core extraction.

The old module name points to the moved module itself, not a copy, so code and tests that patch
attributes here (e.g. `fetch_live_intensity`) patch the real code.
"""

import sys

from .core import carbon as _moved

sys.modules[__name__] = _moved
