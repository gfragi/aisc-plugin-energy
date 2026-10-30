"""The plugin's AISC contract (measure names, units, dimensions, report files) stays as in the baseline.

The baseline was written from the code before the core extraction. If a change to the contract is
intended, say so, then rewrite it with `uv run python scripts/contract_snapshot.py --write`.
"""

import json

from contract_snapshot import BASELINE, snapshot


def test_contract_matches_baseline():
    baseline = json.loads(BASELINE.read_text())
    current = snapshot()
    for name in baseline:
        for key in baseline[name]:
            assert current[name][key] == baseline[name][key], f"{name}.{key} changed"
    assert current.keys() == baseline.keys()
