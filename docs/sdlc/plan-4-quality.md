# Plan, step 4: pluggable quality metrics (R6)

Spec: `docs/sdlc/spec.md`, step 4. Intent: `docs/sdlc/intent.md`. Builds on steps 1–3
(`docs/sdlc/plan-1-core.md`, `plan-2-onnx-adapter.md`, `plan-3-callable-cli.md`). Status: approved,
2026-10-31.

## Context

Quality is fixed today: accuracy or R², chosen from the target column, always "higher is better", with a
0.01 tolerance. Pilots need their own metrics: FNMR@FMR (lower is better, where 0.001 matters), rank-1,
or a score from their own evaluation code. Several metrics may apply to one run. R6: a custom metric
appears **by its own name** in the measures, the CSV, the JSON and the interpretation report.

Decisions (agreed):
- **Several metrics per run.** The first is the *primary* metric. It fills the existing
  `quality_metric` / `quality_score` fields and drives the verdicts. Further metrics get extra CSV
  columns and JSON entries, which appear only when present, so AISC files don't change.
- **"Measures" for the CLI:** the CLI writes a `measures.json` in the plugin's shape, where each quality
  measure is named after its metric (e.g. `FNMR@FMR=1e-4`). AISC keeps its "Model Quality" measure with
  the metric name in the description, so its contract is unchanged.

To keep the CLI's measures and the AISC measures from drifting apart, the measure definitions (`METRICS`,
the contention errors, "Reliable Measurements") move from the AISC frontend into core. Both frontends
use them.

AISC behaviour stays unchanged (R2): the contract test, the 18 byte-identical golden reports, and a new
golden comparison of `measures.json`.

## Design

**`QualityMetric` protocol, `core/quality.py`** (spec interface, plus two optional attributes):

```python
class QualityMetric(Protocol):
    name: str  # "Accuracy", "R²", "FNMR@FMR=1e-4", "Rank-1"

    def score(self, workload) -> float: ...  # runs after measuring, outside the tracker

    # optional, read with defaults: higher_is_better = True, negligible = 0.01
```

- `QualityResult` gains `higher_is_better: bool = True` and `negligible: float = 0.01` as its last
  fields. `task` becomes optional (`None` for custom metrics). Existing positional construction keeps
  working.
- Built-in metrics:
  - `TaskQuality(y_true, task)`: today's accuracy / R² logic from `compute_quality`. Its name is resolved
    from the task ("Accuracy" or "R²"). The AISC plugin uses it.
  - `Accuracy(y_true)` and `R2(y_true)`: the same, with a fixed task.
  - `MetricFunction(name, fn, *, higher_is_better=True, negligible=0.01)`: any `fn(workload) -> float`.
    This is the easy way to wrap a pilot's own evaluation code.
- Predictions for metrics: `OnnxWorkload.predict()` already exists. `CallableWorkload` gains `data` and
  `predict()`, which is `fn(data)` over all of it.

**Runs, `core/run.py` and `core/result.py`.**
- `measure_variants(..., quality: Sequence[QualityMetric] = ())` replaces the `score` callback from
  step 3. Each metric is scored per variant after measuring.
- `VariantOutput.qualities: list[QualityResult]`. `VariantOutput.quality` stays as a read-only property
  returning the primary result, so the reports, the plugin and existing tests keep working.
  Construction: the existing `VariantOutput(measurement, quality)` call form stays valid, with the second
  argument being the primary metric.
- `core.run.Comparison(variants, quality=())`: what a CLI target may return instead of a plain list of
  variants.

**Reports, `core/report.py`.**
- Verdicts and comparisons respect `higher_is_better` and `negligible`. A drop means "worse": for FNMR,
  an increase. "Small" stays 2 × `negligible`. With accuracy (higher, 0.01) every sentence is as today, so
  the golden reports stay byte-identical.
- The comparison section names the metric and its direction, e.g. "FNMR@FMR=1e-4 0.0120 vs 0.0100 (lower
  is better)".
- With several metrics:
  - CSV adds `quality_2_metric`, `quality_2_score`, … for the extra ones;
  - JSON adds `"qualities": [{metric, score, higher_is_better}, …]` with all of them;
  - the interpretation lists every metric per variant.

  None of this appears with a single metric.

**Measures, new `core/measures.py`.**
- Moves from `frontends/aisc_plugin.py`: `METRICS` (name → unit, direction, description),
  `CONTENTION_SENSITIVE` and `contention_error()`, plus the body of `export_metrics()` as
  `measure_rows(output, *, quality_name=None) -> list[dict]`. Rows are plain dicts with the keys of the
  plugin's measures, and directions as the strings `"higher"`, `"lower"`, `"neutral"`.
- `quality_name="Model Quality"` (AISC): only the primary metric, named as today, with the metric name
  as the description.
- `quality_name=None` (CLI): one row per metric, named after the metric, with its own direction.
- The plugin's `export_metrics()` becomes `[Measure(**row, direction=MetricDirection(row["direction"]))
  for row in measure_rows(output, quality_name="Model Quality")]`. `get_metrics()` and the charts still
  read `METRICS`, now imported from core.

**CLI and example.**
- `TARGET` may return a list of variants (as now) or a `Comparison(variants, quality=[...])`.
- The CLI also writes `measures.json` (rows plus an ISO `time`), and prints quality rows in its table.
- `examples/sklearn_batch_sizes.py` returns a `Comparison` with `Accuracy(y_test)` and a custom metric,
  e.g. `MetricFunction("Error rate", ..., higher_is_better=False)`, to show both kinds.

## Files that change

| File | Change |
|---|---|
| `core/quality.py` | `QualityMetric` protocol; `QualityResult` fields; `TaskQuality`, `Accuracy`, `R2`, `MetricFunction` |
| `core/result.py` | `VariantOutput.qualities` + `quality` property |
| `core/run.py` | `quality=` metrics replace `score=`; `Comparison` |
| `core/report.py` | direction- and tolerance-aware verdicts; extra metrics in CSV/JSON/interpretation |
| `core/measures.py` | new: `METRICS`, `CONTENTION_SENSITIVE`, `contention_error`, `measure_rows()` |
| `core/__init__.py` | export the new names |
| `adapters/callable.py` | `CallableWorkload.data`, `predict()` |
| `frontends/aisc_plugin.py` | uses `TaskQuality`, `measure_rows()`; same contract |
| `frontends/cli.py` | accepts `Comparison`, writes `measures.json`, prints quality |
| `examples/sklearn_batch_sizes.py` | accuracy + a custom metric |
| `tests/` | metric tests, R6 end-to-end, measures golden check; imports of `METRICS`/`contention_error` follow the move (import lines only) |
| `README.md`, `docs/ARCHITECTURE.md` | writing a metric; `measures.json` from the CLI; code map |

## Order of work

One commit each. Tests, ruff, `contract_snapshot.py --check` and the golden comparison pass after every
commit. The user commits; I suggest messages as subject plus body.

1. **Metrics in core.** The `QualityMetric` protocol, the `QualityResult` fields, the built-ins,
   `VariantOutput.qualities`, `measure_variants(quality=…)`, `CallableWorkload.predict()`. The plugin
   switches to `TaskQuality`. Contract and goldens unchanged.
2. **Reports.** Direction and tolerance in the verdicts and comparison; extra metrics in CSV, JSON and
   interpretation. Golden reports stay byte-identical; new tests cover "lower is better" and several
   metrics.
3. **Measures in core.** `core/measures.py`; the plugin's `export_metrics()` uses it. Before this commit, a
   golden `measures.json` is written from the plugin for fixed inputs; afterwards it must be identical
   apart from `time`. Two test imports change to the new module, import lines only.
4. **CLI and example (R6 end to end).** `Comparison` targets, `measures.json`, quality in the table, the
   updated example, an end-to-end test that the custom metric's name appears in all four outputs, docs.

## Risks

| Risk | Mitigation |
|---|---|
| AISC quality text or values change | `TaskQuality` reuses `compute_quality` unchanged. Golden reports and the contract test after every commit |
| Moving `export_metrics` changes AISC measures | Golden `measures.json` (all fields but `time`) compared before and after commit 3; the contract test covers names, units, directions, dimensions |
| `VariantOutput(measurement, quality)` call sites break | The constructor accepts the old second argument; the `quality` property returns the primary metric |
| "Lower is better" mis-handled in the verdict | Tests with FNMR-like metrics in both the INT8 section and the comparison section |
| A metric is slow or fails | It runs after the tracker stops. A failing metric is logged and left out of that variant's results, rather than aborting the run; the report says it is missing |
| Custom metric names clash with measure names (e.g. "Throughput") | The CLI refuses a metric whose name equals a built-in measure name, with a clear error |

## Proof

- **R6:** `tests/test_cli.py` runs the example. The custom metric "Error rate" must appear by name in:
  - `measures.json` (as a measure named "Error rate", direction `lower`);
  - `energy_summary.csv` (`quality_2_metric`);
  - `energy_report.json` (`qualities`);
  - `results_interpretation.md`.

  "Accuracy" must be the primary metric in `quality_metric`.
- Unit tests:
  - built-in metrics equal `compute_quality` on the same data;
  - `MetricFunction` passes through name, direction and tolerance;
  - the INT8 verdict for a lower-is-better metric calls an increase a drop;
  - several metrics produce the extra columns and keys only when there is more than one.
- **R2:**
  - contract test after every commit;
  - the 18 golden reports byte-identical;
  - golden `measures.json` identical apart from `time` (commit 3);
  - `run_local.py` and `demo.py --skip-contention` give the same rows.
- `uv run pytest`, `uv run ruff check . && uv run ruff format --check .` pass.
