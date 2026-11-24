# Plan: one energy boundary, gross and above-idle energy, honest labels (R10)

Spec: R10 in `docs/sdlc/spec.md`, step 9. Status: approved and built, 2026-11-29.

## Context

The T4.6 doc *AI Workload Energy Measurement and Common Method* lists five fixes for the plugin:

1. **Labels.** The local LLM figure is estimated, not measured. Repo text says "Same machine (measured)".
2. **Wording.** "whole machine" really means CPU package (RAPL) + RAM (estimated). CodeCarbon 3.3.1 reads RAPL for the package only, and always models RAM.
3. **One boundary in both modes.** With RAPL the ONNX plugin reports gross package energy. In `process` mode without RAPL it reports the process's share, with no idle floor. So *Energy Savings vs FP32* depends on the host.
4. **Gross and above-idle energy.** Report both. The LLM plugin reads idle power but doesn't subtract it. ONNX has no idle reading.
5. **Per-variant time windows in monitoring events.** Today every event carries the whole run's `started_at`/`ended_at`.

Your decisions:
- Gross energy plus an idle read on every host: ONNX always uses `machine` mode.
- The existing measure names report **above-idle** energy. New measures add the **gross** figures.

This changes reported values and event content (items 3–5). Measure names stay, but the AISC contract changes, so it gets announced as one. The plan will be saved to `docs/sdlc/plan-r10-energy-boundary.md`, and R10 will be added to `spec.md`.

## Files that change

**Core**
- `core/measure.py`
  - `IdleBaseline` gets `cpu_power_w`, `ram_power_w` and `gpu_power_w`, read from `final_emissions_data`. `power_w` stays the total.
  - New pure helper `above_idle(gross_kwh, idle_w, duration_s) = max(gross − idle_w·duration/3.6e6, 0)`.
  - `measure()` gets a new param `idle: IdleBaseline | None`. When it is set:
    - each component (CPU, RAM, GPU) is reduced by its own idle power;
    - emissions scale by the above/gross ratio;
    - gross values are kept.
  - `background_from` keeps its current job: contention for out-of-process work.
- `core/result.py`, `MeasurementResult`:
  - `energy_kwh`, `cpu/ram/gpu_energy_kwh` and `emissions_kg` hold above-idle values.
  - New fields `gross_energy_kwh` and `gross_emissions_kg`. `None` means no idle read, so gross equals the reported value.
  - New properties `gross_energy_uj_per_inference` and `idle_energy_kwh`.
  - `average_power_w` and `carbon_intensity_g_per_kwh` switch to gross, so they never divide by an above-idle 0.
  - `summary()` adds `gross_energy_kwh`, `gross_emissions_kg`, `gross_energy_uj_per_inference` and `idle_power_w`.
- `core/run.py`: `measure_variants(..., idle_baseline_s=0.0)`. When it is > 0, one idle read runs before the first variant and is passed as `idle` to every `measure()`.
- `core/measures.py`:
  - New ONNX measures: `Gross Energy Consumed` (Wh), `Gross Energy per Inference` (µJ) and `Idle Baseline Power` (W).
  - New per-unit measures: `Gross Energy Consumed` and `Gross Energy per {Unit}`, both in `MEASURED_ONLY` so EcoLogits runs don't get them.
  - Descriptions say "above the idle machine". Average Power becomes "gross power draw: CPU package + RAM (RAM estimated); see measurement_mode".
- `core/report.py`:
  - The interpretation explains gross vs above-idle and the idle share.
  - Line 293 "whole machine's energy" changes to the CPU package + RAM wording.
- `core/export.py`:
  - `started_at`/`ended_at` come from each variant's own measurement.
  - Metrics add `gross_energy_kwh`, `gross_energy_uj_per_inference` (or `gross_energy_j_per_{unit}`) and `idle_power_w`.
  - Docstring updated.

**Front ends**
- `frontends/aisc_form.py`:
  - Remove the `tracking_mode` field. A saved config's extra key is ignored, because pydantic's default is ignore.
  - Keep the `TrackingMode` enum so it can still be imported.
  - Add `idle_baseline_seconds` (default 10, 2–300), with the same wording as the LLM form.
- `frontends/aisc_plugin.py`: `tracking_mode="machine"`, and pass `idle_baseline_s`.
- `frontends/aisc_llm_plugin.py`:
  - Pass the baseline as `idle` as well as `background_from`.
  - The log line "measured (same machine)" becomes "CodeCarbon on this machine".
  - The description's "whole machine's energy is measured" changes to the CPU package (RAPL) + RAM (estimated) wording, with a note that it is `estimated-tdp` without RAPL, e.g. on Docker Desktop.
- `frontends/aisc_llm_form.py`: same wording fix in the `location` help.
- `frontends/cli.py`: `tracking_mode="machine"`, and a new `--idle-baseline SECONDS` option (default 10).

**Docs**
- `README.md` (lines 231 and 295), `docs/ARCHITECTURE.md` (line 88; the "whole machine's CPU use" lines stay, because they are correct), `docs/sdlc/spec.md` (R9 wording, new R10 row) and `docs/sdlc/plan-r9-llm.md:212`.
- A "Contract change" note in README listing the new measures, CSV/JSON keys and event metrics, and the per-variant windows.

**Tests and contract**
- New tests:
  - `above_idle` math and the floor at 0;
  - `measure(idle=...)` gives gross ≥ above-idle, with components that sum;
  - ONNX plugin: machine mode, gross and idle measures present, savings computed on above-idle;
  - per-unit gross measures, measured runs only;
  - events carry per-variant windows.
- Existing tests that assert intended old behaviour (a shared run window, process mode) are updated to the new behaviour and listed for you. None are deleted.
- `tests/contract/*.json` are rewritten with `scripts/contract_snapshot.py --write` after the diff is checked. The snapshot configs use `idle_baseline_seconds: 2`.

## Order of work

1. Core math and data: `IdleBaseline`, `above_idle`, `measure(idle=)`, `MeasurementResult` fields and properties, plus their tests.
2. `run.py` and the front ends: ONNX machine mode and idle read, LLM subtraction, CLI.
3. Measures, report and export, plus their tests.
4. Wording and labels across the front ends and docs.
5. Contract: run the snapshot, check that only the intended additions differ, rewrite the baselines, write the contract-change note.
6. Write `docs/sdlc/plan-r10-energy-boundary.md` and the spec row.

## Risks

- **Values change.** ONNX numbers on non-RAPL hosts move from "process share" to "above idle in machine mode". Savings vs FP32 move with them. This is announced as a contract change; the names stay.
- **One idle read for all variants.** Drift between variants is not caught. Contention checks still run per variant.
- **Above-idle can be 0** on a near-idle TDP model (u³ is small for light loads). Floored at 0, with gross always reported beside it. Savings guard against a 0 baseline (existing `> 0` check).
- **RAM is constant in machine mode** (5 W per DIMM), so RAM above idle is about 0. That is correct, and the report says so.
- **Each run takes 10 s longer** by default (the idle read).
- Out of the repo: the GA slides need the same label correction, which you'll make yourself.

## Proof

- `uv run pytest`, then `uv run ruff check . && uv run ruff format --check .`
- `uv run python scripts/run_local.py datasets/classification_mlp.onnx datasets/classification_test.csv --target target --contention-threshold 30`, to check the report shows gross, above-idle and idle power, and that `hardware.tracking_mode` is `machine`.
- `uv run python scripts/demo.py --skip-contention` and `uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants --contention-threshold 30`
- Contract snapshot diff: only additions (new measures and keys) plus changed descriptions. No renamed or removed measure, unit or dimension.

## Added during the build

- **An idle reading as high as the run.** On a busy desktop, a short idle read can come out as high as the
  run's own reading, so the CPU energy above idle floors to 0. On this Mac that happened often with the
  tests' 0.2 s runs, about 1 variant in 16 at 2 s, and in none of 6 at the defaults (5 s run, 10 s idle).
  Such a variant now gets `idle_reached_run`:
  - it counts as `contention`, so its energy measures carry an error and the event says `reliable: false`;
  - the report and the logs say why.
  - *Energy Savings vs FP32* is still reported (0, with the error) when fp32 has no energy above idle, so
    the set of measures doesn't depend on noise. No contract key changed.
- **Tests.** The ONNX plugin tests (`test_plugin.py`, and the plugin runs in `test_export.py`) check plumbing
  with 0.2 s runs, so they use a fixed, quiet idle reading (`conftest.quiet_idle`). Their assertions are
  unchanged. The noisy case is tested on its own in `test_energy_boundary.py`.
- **Existing tests updated to the new behaviour:**
  - `test_export.py`: per-variant windows instead of the run's span;
  - `test_estimate.py`: `idle_power_w` is now a report key, empty for an estimate;
  - `test_per_unit_reports.py`: the new idle-share wording.
  - The CLI tests and `FAST_CONFIG` use a 2 s idle read, for speed.

## Results (2026-11-29, Apple Silicon, native, `estimated-tdp`)

- `uv run pytest`: 212 passed, four runs in a row. Ruff check clean. Format clean, except
  `examples/sklearn_batch_sizes.py`, whose uncommitted trailing space predates this work.
- `run_local.py` (classification, threshold 30%):

  | | fp32 | int8 |
  |---|---|---|
  | Gross energy per inference | 1.66 µJ | 3.94 µJ |
  | Above idle | 0.87 µJ | 2.21 µJ |

  The idle read was 11.5 W, about 45% of gross. Both variants were reliable, and the report's
  `hardware.tracking_mode` is `machine`.
- `demo.py --skip-contention` and the CLI batch-size example run to the end.
- Contract snapshot: only additions (the new measures and keys); `idle_power_w` moved within the LLM CSV
  header.
