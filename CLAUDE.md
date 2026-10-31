# aisc-plugin-energy

AISC evaluation plugin that measures inference energy and carbon footprint with CodeCarbon (today:
tabular ONNX, FP32 vs INT8). Usage: `README.md`. Internals: `docs/ARCHITECTURE.md`.

## Current work

Generalising into a core measurement framework with adapters. Read `docs/sdlc/intent.md` and
`docs/sdlc/spec.md`. Work one spec step at a time: start in plan mode, write the approved plan to
`docs/sdlc/plan-<step>.md` (sections: Files that change, Order of work, Risks, Proof), then build.

## Commands

- `uv sync --dev`
- `uv run pytest`
- `uv run ruff check . && uv run ruff format --check .`
- `uv run python scripts/run_local.py datasets/classification_mlp.onnx datasets/classification_test.csv --target target --contention-threshold 30`
- `uv run python scripts/demo.py --skip-contention`
- `uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants --contention-threshold 30`

## Conventions

- Heavy imports (numpy, pandas, onnxruntime, codecarbon, requests) go inside functions.
- `energy_footprint.InferenceEnergyPlugin` stays importable from the package root.
- Measure names, units, dimensions and report files are a public contract with AISC: do not change
  them without saying so.
- Never weaken or delete an existing test to make a change pass.
- No partner-confidential details in code, docs or commits (public repo).

## Things Claude gets wrong

(Add an entry when the same mistake happens twice.)
