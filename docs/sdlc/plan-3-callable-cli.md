# Plan, step 3: callable adapter and CLI (R3, R4, R5)

Spec: `docs/sdlc/spec.md`, step 3. Intent: `docs/sdlc/intent.md`. Builds on steps 1–2
(`docs/sdlc/plan-1-core.md`, `docs/sdlc/plan-2-onnx-adapter.md`). Status: approved, 2026-10-31.
Prerequisite: step 2's commit 4 is committed.

## Context

After step 2, the method lives in `core/`, but the only way to use it is the AISC plugin with an ONNX
model. Pilots need to measure models that are not ONNX (scikit-learn, TabPFN, LLM calls, closed SDKs),
on their own machine, and share only the reports. Step 3 adds:

- **a callable adapter**, so any Python function is a workload (R3);
- **a standalone CLI**, `energy-footprint measure`, that writes the same three report files (R3);
- **correct measurement of microsecond-scale operations** (R4);
- **any number of variants** of any kind, with FP32/INT8 as one instance (R5).

AISC behaviour stays unchanged (R2 keeps holding).

Decisions (agreed):
- **Report keys stay as they are.** The CLI's CSV/JSON use today's keys (`inferences`,
  `energy_uj_per_inference`, …), read as "per unit". The CLI's JSON adds a top-level `"unit"` key, and
  the interpretation says "per enrolment" etc. when the unit isn't "inference". AISC's files don't
  change.
- **R3 is proven with scikit-learn** (already a dependency): one model at three batch sizes, which also
  proves R5. TabPFN can be a second example later.

Out of scope here: pluggable quality metrics (step 4; the CLI reports no quality yet) and repeated
trials (step 5).

## Design

**Shared orchestration, `core/run.py`.** Today the plugin's `evaluate()` loops over variants: build,
measure, score quality. The CLI needs the same loop, so it moves to core as
`measure_variants(variants, settings, *, warmup_runs, repetitions, min_duration_s,
contention_threshold_pct, on_pass=None, score=None) -> list[VariantOutput]`.
- `on_pass(index, variant_name, passes, elapsed)` reports progress.
- `score(workload) -> QualityResult | None` is the hook step 4 turns into `QualityMetric`.
- The plugin keeps its AISC progress reporting and its log messages, and passes a `score` that does
  today's `compute_quality(y_true, workload.predict(), task)`.

**Callable adapter, `adapters/callable.py`.**
- `CallableWorkload(fn, batches, unit="inference", count=len)`: `run(batch)` calls `fn(batch)` and returns
  `count(batch)`.
- `CallableVariant(name, fn, data, *, batch_size=0, unit="inference", count=len, prepare=None)`:
  `build()` splits `data` into batches (`.iloc` for DataFrames, slicing for arrays and lists; 0 = one
  batch) and returns a `CallableWorkload`.

**Microsecond operations (R4), `core/measure.py` and `core/result.py`.** Today every batch latency is kept,
so a 1 µs operation over 5 s would store about 5 million floats and write them all into
`energy_report.json`.
- Keep an exact running count and sum of batch latencies, and at most `MAX_STORED_LATENCIES = 100_000`
  samples. Past the cap, use reservoir sampling with a fixed seed, so runs are reproducible.
- Mean latency and throughput come from the exact sum. P95 comes from the samples, exact below the cap.
- The new fields (`latency_count`, `latency_sum_s`) stay out of `summary()`, like `units`. Below the cap
  (every AISC run today), every value is the same as before.
- Docs: for very fast operations, let one batch do many units, so per-call overhead (about 0.1 µs of
  timing) is spread out.

**N variants in the report (R5), `core/report.py`.**
- The "Should you use INT8?" section stays for an `fp32` + `int8` pair, unchanged.
- Any other set gets a new `## How the variants compare` section: each variant against the first, on
  energy per unit and latency, with the same 5% "no clear difference" rule.
- Unit wording: "per inference" stays when the unit is "inference". Otherwise it says "per <unit>"; the
  "at scale" table follows the same rule.
- `RunConfig` attributes become optional: the "Settings used" section lists only the settings the run
  has, so the CLI doesn't show "Compare with INT8: no". AISC's `ConfigForm` has them all, so its section
  is unchanged.

**CLI, `frontends/cli.py`.**
- Console script `energy-footprint` in `pyproject.toml`; also `python -m energy_footprint.frontends.cli`.
- Command: `energy-footprint measure TARGET [--seconds 5] [--repetitions 10] [--warmup 3]
  [--contention-threshold 10] [--country LUX] [--intensity G] [--out reports/]`.
- `TARGET` is `path/to/file.py:function` or `package.module:function`; the function returns a list of
  `Variant`s.
- Uses `core.resolve_intensity`, `measure_variants` and the three report functions.
- Prints a per-variant table like `run_local.py` and lists any unreliable results.
- No AISC imports, so a pilot can run it on their own machine.

**Example, `examples/sklearn_batch_sizes.py`.** `variants()` trains a small scikit-learn classifier on
synthetic data and returns three `CallableVariant`s of `model.predict` at batch sizes 1, 64 and all
rows.

## Files that change

| File | Change |
|---|---|
| `core/run.py` | new: `measure_variants()` |
| `core/measure.py`, `core/result.py` | running latency stats, latency cap with fixed-seed reservoir, new fields kept out of `summary()` |
| `core/report.py` | `## How the variants compare` for non-FP32/INT8 sets; unit wording; optional `RunConfig` attributes; `"unit"` JSON key when not "inference" |
| `core/__init__.py` | export `measure_variants` |
| `adapters/callable.py` | new: `CallableWorkload`, `CallableVariant` |
| `frontends/aisc_plugin.py` | `evaluate()` uses `measure_variants()`; AISC progress, logs and quality unchanged |
| `frontends/cli.py` | new: the CLI |
| `pyproject.toml` | `[project.scripts] energy-footprint = "energy_footprint.frontends.cli:main"` |
| `examples/sklearn_batch_sizes.py` | new: the R3/R5 example |
| `tests/` | new `test_callable_adapter.py`, `test_cli.py`, and an R4 test (see Proof) |
| `README.md`, `docs/ARCHITECTURE.md` | CLI usage, callable adapter, fast-operation guidance, code map |

The boundary test already covers `core/` and `adapters/`. `adapters/callable.py` imports nothing heavy at
module level.

## Order of work

One commit each. Tests, ruff and `contract_snapshot.py --check` pass after every commit. The user
commits; I suggest messages as subject plus body.

1. **Latency cap (R4 groundwork).** Running stats and the cap in core; a test with a microsecond
   workload. The contract stays unchanged.
2. **`measure_variants()` in core.** The plugin switches to it; the contract stays unchanged.
3. **Callable adapter.** `adapters/callable.py` and its tests (batching for list / numpy / DataFrame,
   units counted, unit name passed through).
4. **Report for N variants and other units (R5).** New comparison section, unit wording, optional
   settings, `"unit"` JSON key. The AISC contract stays unchanged; a test covers three variants.
5. **CLI and example (R3).** `frontends/cli.py`, console script, `examples/sklearn_batch_sizes.py`, an
   end-to-end CLI test, README and ARCHITECTURE.

## Risks

| Risk | Mitigation |
|---|---|
| The latency cap changes AISC values | Below 100,000 batches, all values are computed exactly as now. The contract test covers structure, and an existing-runs comparison covers values within noise |
| Harness overhead inflates per-unit energy for µs operations | Documented. Inner batching is recommended. The R4 test checks plausibility, not a precise value |
| The comparison section differs from the INT8 verdict | Same thresholds and wording. The INT8 section is untouched, so AISC reports don't change |
| CLI runs arbitrary user code | It's the user's own code on their own machine (same as `python file.py`). Stated in the CLI help |
| The CLI pulls in AISC dependencies | The CLI imports no AISC module. The distribution still depends on `aisc-plugin-interface`; making it optional (extras) is noted for later |
| Refactoring `evaluate()` changes progress or log behaviour | Progress values and log messages stay the same; existing progress and log tests cover them |

## Proof

- **R3:** `tests/test_cli.py` runs `python -m energy_footprint.frontends.cli measure
  examples/sklearn_batch_sizes.py:variants --seconds 0.3 --out <tmp>`. It checks:
  - it exits 0;
  - it writes `energy_summary.csv` (3 rows), `energy_report.json` and `results_interpretation.md`;
  - the interpretation has "How the variants compare".

  By hand: `uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants`.
- **R4:** a workload whose `run()` takes about 1 µs, measured with `min_duration_s=0.5`. It must:
  - reach at least 0.5 s;
  - count at least 100,000 units;
  - report finite, positive energy per unit;
  - store no more than `MAX_STORED_LATENCIES` latencies;
  - match `latency_count` to the number of batches run;
  - produce an `energy_report.json` under 5 MB.
- **R5:** three batch-size variants give three rows in CSV and JSON, three in the "at scale" table, and
  the comparison section names all three.
- **R2:** `tests/test_contract.py` and `contract_snapshot.py --check` pass after every commit;
  `run_local.py` and `demo.py --skip-contention` give the same rows and units.
- `uv run pytest`, `uv run ruff check . && uv run ruff format --check .` pass.

## Open questions, for later steps

- The distribution still requires `aisc-plugin-interface`. Split it into an extra (`energy-footprint[aisc]`)
  so pilots install only the core and CLI?
- Should the CLI's reports be uploadable into AISC (intent open question)? Nothing here prevents it,
  since the file format is the same.
