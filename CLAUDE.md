# aisc-plugin-energy

AISC evaluation plugins that measure inference energy and carbon footprint: Inference Energy (tabular ONNX,
FP32 vs INT8) and LLM Energy (OpenAI-compatible endpoints). Usage: `README.md`. Internals:
`docs/ARCHITECTURE.md`.

The measurement core, adapters and CLI live in `gfragi/energy-footprint`, pinned by Git tag in
`pyproject.toml`. Changes to how energy is measured go there; this repo holds the AISC side.

## Commands

- `uv sync --dev`
- `uv run pytest`
- `uv run ruff check . && uv run ruff format --check .`
- `uv run python scripts/run_local.py datasets/classification_mlp.onnx datasets/classification_test.csv --target target --contention-threshold 30`
- `uv run python scripts/demo.py --skip-contention`

## Conventions

- Heavy imports (numpy, pandas, onnxruntime, codecarbon, requests) and every `energy_footprint` import go
  inside functions: the AISC backend lists the plugins without installing their dependencies. Values the
  backend needs earlier are copies in `contract.py`, checked by `tests/test_contract_copies.py`.
- `aisc_plugin_energy.InferenceEnergyPlugin` and `aisc_plugin_energy.LlmEnergyPlugin` stay importable from
  the package root, and the module folder keeps the package's name (AISC's loader requires it).
- Measure names, units, dimensions and report files are a public contract with AISC: do not change
  them without saying so.
- Never weaken or delete an existing test to make a change pass.
- No partner-confidential details in code, docs or commits (public repo).

## Things Claude gets wrong

(Add an entry when the same mistake happens twice.)
