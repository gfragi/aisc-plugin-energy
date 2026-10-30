# Plan, step 2: ONNX as the first adapter, the plugin as a frontend (R2)

Spec: `docs/sdlc/spec.md`, step 2. Intent: `docs/sdlc/intent.md`. Builds on step 1
(`docs/sdlc/plan-1-core.md`). Status: approved, 2026-10-30.

## Context

Step 1 moved the measurement method into `core/`. The rest of the package still mixes two concerns:
ONNX-specific code (feeds, batching, the INT8 copy, `OnnxWorkload`) and AISC-specific code (the
plugin, its form, its input providers). Step 2 gives each concern its place, as the spec's layout
shows:

- `adapters/onnx_tabular.py`: what is measured for an ONNX model. It holds the workload, and the
  FP32/INT8 **variants** as instances of a general `Variant` protocol in core.
- `frontends/`: where it runs. The AISC plugin, its form and its input providers.

AISC behaviour must not change (R2). Discovery is safe: the eval worker loads
`energy_footprint:InferenceEnergyPlugin` with `getattr` on the package root, and the backend scans the
root module for plugin classes. Neither stores a submodule path. `energy_footprint/__init__.py` keeps
re-exporting the class.

Decisions:
- **The old module names are removed at the end of this step,** as step 1's plan said:
  `plugin`, `config_form`, `measurement`, `onnx_feeds`, `model_input_provider`,
  `data_input_provider`, `carbon_intensity`, `quality`, `interpretation`. That changes about 15 import
  lines in `tests/` (two of them `monkeypatch` targets). Only the import paths change; no assertion is
  edited or removed. This is a rename, not a weakened test, and the commit says so.
- **`measure_inference()` goes away.** The plugin builds variants and calls `core.measure()` directly.
- **Variants are introduced, but only FP32/INT8 exist.** Several variants of other kinds (R5) come in
  step 3, and pluggable quality in step 4. Here the ONNX workload gets a `predict()` so the plugin
  scores quality without reaching into the session.
- **Fix from step 1:** `core/__init__.py` gets the public names step 1's plan listed but did not add.

## Files that change

| New path | Contents | From |
|---|---|---|
| `core/measure.py` | + `Variant` protocol (`name`, `build() -> Workload`) | new |
| `core/__init__.py` | public names: `measure`, `Workload`, `Variant`, `TrackerSettings`, `MeasurementResult`, `VariantOutput`, `EvaluationOutput`, `resolve_intensity`, `interpret`, `summary_csv`, `report_json` | missed in step 1 |
| `adapters/__init__.py` | short docstring: what an adapter is | new |
| `adapters/onnx_tabular.py` | `Feeds`, `build_feeds`, `batch_slices`, `slice_feeds` (from `onnx_feeds.py`, via `git mv`); `OnnxModel`, `quantize_int8`, `_quiet_quantizer` (from `model_input_provider.py`); `OnnxWorkload` (from `measurement.py`) + `predict()`; new `OnnxVariant(name, model, features, batch_size)` whose `build()` creates the session and feeds and returns an `OnnxWorkload` | moved, plus `OnnxVariant` |
| `frontends/__init__.py` | short docstring | new |
| `frontends/aisc_plugin.py` | `InferenceEnergyPlugin`, `METRICS`, `CONTENTION_SENSITIVE`, `contention_error`, project-setting keys | `plugin.py` (`git mv`) |
| `frontends/aisc_form.py` | `ConfigForm`, `TrackingMode`, `FORM_UI_SCHEMA` | `config_form.py` (`git mv`) |
| `frontends/aisc_inputs.py` | `OnnxModelProvider`, `DataFrameProvider` (they subclass AISC's `BaseInputProvider`) | `model_input_provider.py`, `data_input_provider.py` |
| `__init__.py` | `from .frontends.aisc_plugin import InferenceEnergyPlugin` | changed |

The plugin's `evaluate()` becomes:
1. Build `[OnnxVariant("fp32", model, …)]`, and add `OnnxVariant("int8", quantize_int8(model), …)`
   when *Compare with INT8* is on. Quantization stays wrapped in the same try/except and log message.
2. For each variant: `workload = variant.build()`, then `core.measure(workload, settings, variant=…)`
   with the same arguments and progress callback as today.
3. If a target is set, `compute_quality(y_true, workload.predict(), task)`.

The logging, contention warning, `EvaluationOutput` and report upload are unchanged.

Tests and docs:
- `tests/test_core_boundary.py`: also checks `adapters/`. Adapters must not import
  `aisc_plugin_interface`, and must not import heavy libraries, `onnxruntime` and `onnx` included, at
  module level, because the backend imports the package without them. Core's rules stay as they are.
- New test: `OnnxVariant("int8", …).build()` returns a workload whose `predict()` has one prediction per
  row, and that the FP32/INT8 pair satisfies the `Variant` protocol.
- `docs/ARCHITECTURE.md` (code map and the "Code map" import rule) and `README.md` (if it names module
  paths).

## Order of work

One commit each; tests, ruff and `scripts/contract_snapshot.py --check` pass after every commit. The
user commits; I suggest messages, given as subject plus body (recent commits lost their subject line).

1. **Variant protocol and core API.** `Variant` in `core/measure.py`; public names in `core/__init__.py`.
2. **ONNX adapter.** `git mv onnx_feeds.py adapters/onnx_tabular.py`. Move `OnnxModel`/`quantize_int8`
   and `OnnxWorkload` into it, add `predict()` and `OnnxVariant`. The plugin switches to variants and
   `core.measure()`, and `measure_inference()` is removed. The old names `onnx_feeds` and
   `measurement` point to the new modules (the `sys.modules` pattern from step 1) until commit 4.
   Add the adapter test.
3. **AISC frontend.** `git mv plugin.py frontends/aisc_plugin.py`, `git mv config_form.py
   frontends/aisc_form.py`. The two input providers go to `frontends/aisc_inputs.py`. The root
   `__init__.py` imports from the frontend. Old names point to the new modules until commit 4.
4. **Remove the old names.** Delete the nine old modules and update test imports to the new paths, in
   one mechanical commit with no other change. Extend the boundary test to `adapters/`. Update the docs.

## Risks

| Risk | Mitigation |
|---|---|
| AISC can't find the plugin after the move | The root `__init__.py` re-exports the class; this is how both the backend and the eval worker find it. Check in the local stack after a backend restart |
| The INT8 quantization failure path changes | Same try/except and message, around `quantize_int8` while building the variants list. The existing behaviour stays: log, measure FP32 only |
| Quality differs because prediction moved into the adapter | `predict()` runs the same `session.run` on the full feeds as today. The contract test and the existing quality assertions (`0.5 < accuracy ≤ 1`, `R²` label) cover it |
| `build()` cost (session creation, feeds) lands inside the measurement | `build()` and `prepare()` run before `core.measure()` starts the tracker, as session creation does today |
| `monkeypatch` targets in tests break when names move | Updated in commit 4 to `energy_footprint.core.carbon.fetch_live_intensity`, which is the real function |
| A test edit hides a regression | Commit 4 changes import lines only; its diff is reviewable line by line, and the assertion count stays the same |
| AISC backend's cached plugin is stale in local dev | Restart `aisc-backend` before the manual check; no version bump, nothing AISC-visible changes |

## Proof

- R2: `tests/test_contract.py` and `scripts/contract_snapshot.py --check` pass after every commit.
  `run_local.py` and `demo.py --skip-contention` print the same rows and units, with values within noise
  of step 1's runs.
- The boundary test passes for `core/` and `adapters/`, and its self-checks still catch violations.
- `uv run pytest` passes with the same number of existing tests plus the new adapter test.
  `uv run ruff check . && uv run ruff format --check .` pass.
- Discovery: `python -c "import energy_footprint; print(energy_footprint.InferenceEnergyPlugin.__module__)"`
  shows `energy_footprint.frontends.aisc_plugin`. Optionally, in the local AISC stack after restarting
  `aisc-backend`, the plugin is listed and one evaluation gives the same results page.
