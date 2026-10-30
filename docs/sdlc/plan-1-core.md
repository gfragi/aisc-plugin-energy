# Plan, step 1: extract the core (R1, R2)

Spec: `docs/sdlc/spec.md`, step 1. Intent: `docs/sdlc/intent.md`. Status: approved, 2026-10-30.

## Context

The measurement method is the valuable part of the package, but it is tied to ONNX and AISC. Step 1
moves the method into `src/energy_footprint/core/` with no ONNX or AISC imports (R1), and changes
nothing AISC can see (R2). This step is a pure move: no new features, no renames of measure names,
units, dimensions, report files or CSV/JSON keys. The ONNX code stays outside `core/` and becomes the
first adapter in step 2.

Decisions for this step:
- **Old modules stay as thin re-export shims** (`measurement.py`, `carbon_intensity.py`, `quality.py`,
  `interpretation.py`). Tests and scripts keep their imports, and no test is edited to make the move
  pass. The shims are removed in step 2, when the ONNX adapter and the frontend move.
- **`measure()` takes a `Workload`** (spec interface: `unit`, `prepare`, `batches`, `run`). Today's ONNX
  loop becomes a small `OnnxWorkload` next to `measure_inference()` in `measurement.py`. That module is
  outside `core/`, so the plugin's call (`measure_inference(...)`) is unchanged.
- **`QualityMetric` protocol and `Variant` protocol are not added yet.** Quality moves as-is (step 4
  makes it pluggable); variants stay FP32/INT8 in the plugin (step 3 generalises them).

## Files that change

New, in `src/energy_footprint/core/` (top-level imports: stdlib only; no `onnxruntime`, `onnx`,
`aisc_plugin_interface`, `pydantic`, or imports from the parent package):

| File | Contents | Moved from |
|---|---|---|
| `core/__init__.py` | Public names: `measure`, `Workload`, `TrackerSettings`, `MeasurementResult`, `EvaluationOutput`, `VariantOutput`, `resolve_intensity` | new |
| `core/carbon.py` | `IntensitySource`, `ResolvedIntensity`, `fetch_live_intensity`, `resolve_intensity` (requests stays inside the function) | `carbon_intensity.py`, whole file |
| `core/quality.py` | `TaskType`, `QualityResult`, `infer_task`, `compute_quality` | `quality.py`; `TaskType` from `config_form.py` |
| `core/result.py` | `MeasurementResult`, `VariantOutput`, `EvaluationOutput`, unit constants (`KWH_TO_UJ`, `KG_TO_NG`, `CONTENTION_THRESHOLD_PCT`) | `measurement.py`, `plugin.py` |
| `core/measure.py` | `Workload` protocol, `TrackerSettings`, `measure()`, `create_tracker`, `detect_measurement_mode`, `rapl_readable`, `background_cpu_pct` | `measurement.py` |
| `core/report.py` | `summary_csv(output) -> bytes`, `report_json(output) -> bytes`, `interpret(output) -> str`, verdict thresholds | `plugin._upload_reports`, `interpretation.py` |

Changed:
- `measurement.py`: re-exports from `core`, plus `OnnxWorkload` (holds the session, output names and
  pre-sliced batch feeds from `onnx_feeds.batch_slices` / `slice_feeds`) and `measure_inference()` as
  a wrapper that builds an `OnnxWorkload` and calls `core.measure()` with the same arguments.
- `carbon_intensity.py`, `quality.py`, `interpretation.py`: re-export shims.
- `config_form.py`: imports `TaskType` from `core.quality`, so it stays the same enum object.
- `plugin.py`: imports `EvaluationOutput`/`VariantOutput` from `core.result` (still importable from
  `plugin`), and `_upload_reports` calls `core.report`. `METRICS`, `CONTENTION_SENSITIVE`,
  `contention_error` and `export_metrics` stay here: they are the AISC contract.
- `docs/ARCHITECTURE.md`: code map shows `core/` and the shims.

New tests and tooling:
- `scripts/contract_snapshot.py`: runs the plugin on the sample data (classification with INT8,
  regression without INT8, threshold 100 so the run is always reliable). It records the contract:
  - every measure's name, unit, direction and dimension keys;
  - the artifact file names;
  - the CSV header and the JSON keys (top level and per variant);
  - the `##` headings of `results_interpretation.md`.
  It writes it with `--write`, or compares with `--check`.
- `tests/contract/baseline.json`: the snapshot, captured on today's code **before** any move.
- `tests/test_contract.py`: regenerates the snapshot and compares it with the baseline (R2).
- `tests/test_core_boundary.py`: parses every file in `core/` with `ast`. It fails on:
  - an import of `onnxruntime`, `onnx` or `aisc_plugin_interface` anywhere (R1);
  - a module-level import of `numpy`, `pandas`, `codecarbon`, `psutil`, `requests`, `sklearn` or `pydantic` (the heavy-import convention);
  - any relative import that leaves `core/`.

## Order of work

One commit each; tests and ruff pass after every commit. The user commits; I suggest messages.

1. **Baseline.** Add `scripts/contract_snapshot.py`, `tests/contract/baseline.json` (written from today's
   code) and `tests/test_contract.py`. No source changes.
2. **Carbon and quality.** Create `core/` with `carbon.py` and `quality.py`. Old modules become shims;
   `config_form.TaskType` comes from core.
3. **Result and measure.** Move `MeasurementResult`, the output dataclasses and the measurement loop into
   `core/result.py` and `core/measure.py`. The loop body changes only from `session.run(...)` to
   `units += workload.run(batch)`. `batches()` is materialised once before the loop, as today's
   pre-sliced batches are. `MeasurementResult` gains `units` and `unit`, but `summary()` drops both, so
   CSV and JSON keys stay identical. `inferences` returns `units`.
4. **Report.** Move CSV/JSON building and `interpret()` into `core/report.py`. The settings section reads
   the config by attribute (a small `RunConfig` protocol in `core/report.py` that `ConfigForm`
   satisfies), so core doesn't import the AISC form. The default threshold comes from
   `CONTENTION_THRESHOLD_PCT`.
5. **Boundary test and docs.** Add `tests/test_core_boundary.py`, update the ARCHITECTURE code map.

## Risks

| Risk | Mitigation |
|---|---|
| A CSV/JSON key or measure field changes silently | The contract test is committed first and must pass after every later commit |
| `units` differs from `passes × rows` for ONNX | `OnnxWorkload.run` returns the batch's row count, so the sum per pass equals `rows`. A unit test checks `inferences == passes × rows` |
| Extra per-batch call overhead skews latency | Timing wraps only `workload.run`; batches are pre-sliced once as today. Compare `run_local.py` latency before and after on the same machine (noise only) |
| `TaskType` duplicated, breaking pydantic validation or `==` checks | One definition in `core.quality`, re-exported. The existing config and quality tests cover it |
| Circular imports between `core` and the package | Core never imports from the parent package (boundary test) |
| AISC backend import fails without plugin dependencies | Core's top-level imports are stdlib only (boundary test). `plugin.py` keeps heavy imports inside functions |
| Local AISC shows stale code | The backend caches plugins by version. Restart `aisc-backend` before the manual check. No version bump: nothing AISC-visible changes |

## Proof

- R1: `tests/test_core_boundary.py` passes, and fails when an `import onnxruntime` is added to any
  `core/` file (checked once by hand, not committed).
- R2: `tests/test_contract.py` passes against the baseline from commit 1. By hand:
  - `uv run python scripts/run_local.py datasets/classification_mlp.onnx datasets/classification_test.csv --target target --contention-threshold 30`
    and `uv run python scripts/demo.py --skip-contention` print the same metric table rows and units
    as before;
  - the report files have the same names and structure.
- All existing tests pass unchanged: `uv run pytest`, `uv run ruff check . && uv run ruff format --check .`
- Optional, in the local AISC stack after restarting `aisc-backend`: one evaluation shows the same
  KPI cards, charts, table columns and artifacts.

## Open questions from the intent, as they affect this step

- Package layout: subpackages in one distribution (assumed here).
- Naming "inference" vs "unit": unchanged in this step. `unit` exists internally only; AISC names stay.
