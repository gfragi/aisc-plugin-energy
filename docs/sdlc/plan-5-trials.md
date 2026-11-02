# Plan, step 5: repeated trials and run-to-run variance (R7)

Spec: `docs/sdlc/spec.md`, step 5. Intent: `docs/sdlc/intent.md`. Builds on steps 1–4
(`docs/sdlc/plan-1-core.md` … `plan-4-quality.md`). Status: draft, not yet approved (2026-11-02).
The three decisions below were agreed; the rest awaits review before building.

## Context

Every result today comes from one measurement. Run-to-run variation is left to the user: the verdicts
use a 5% rule of thumb, and the presenter brief and the thesis both flag that rule as unvalidated. R7:
with `trials=n`, report the mean, standard deviation and 95% confidence interval per metric, and flag
high variance in the interpretation report.

Decisions (agreed):
- **AISC:** a new "Trials" field in the evaluation form, **default 1**. AISC results stay exactly as
  today unless a user asks for more. The field's help recommends 3 for numbers you'll report.
- **CLI:** `--trials`, **default 3**, because pilots produce numbers they'll share. `--trials 1` gives a
  quick check.
- **Verdicts:** with 2 or more trials, a difference counts only if the 95% confidence interval of the
  difference excludes zero (Welch's t). With 1 trial, the 5% rule stays, and AISC's defaults keep
  today's text.

## Design

**Trials run interleaved, `core/run.py`.** `measure_variants(..., trials=1)` runs trial 1 of every
variant, then trial 2 of every variant, and so on: A B C, A B C, A B C, not A A A B B B. A slow drift on
the machine (temperature, background work) then affects every variant alike instead of biasing one.
- Each variant is **built once**; `build()` runs before its first trial, outside the measurement.
- Quality metrics are **scored once** per variant, after its last trial. Predictions don't change
  between trials, and scoring stays outside the measurement.
- `VariantOutput.trials: list[MeasurementResult]` holds every trial.
  `VariantOutput.measurement` is the **pooled** result: summed energy, emissions, duration, passes,
  units and latency totals, and the highest background load. With 1 trial it *is* that trial, so
  everything single-trial is unchanged.
- Callbacks: `on_pass(step, name, passes, elapsed)`, where `step` counts measurements across trials
  (0 … trials × variants − 1). With 1 trial it's the variant index as today. `on_measured` is called
  once per variant, when its result is final.

**Statistics, new `core/stats.py`.**
- `TrialStats(n, mean, std, ci_low, ci_high, cv)` from per-trial values. The 95% interval uses Student's
  t, from a small table (df 1–30, 40, 60, 120, ∞) so core needs no SciPy. A test checks the table
  against `scipy.stats.t`, which is already installed through scikit-learn.
- `variant_stats(v)`: `TrialStats` for energy per unit, emissions per unit, mean and P95 latency,
  throughput and average power.
- `difference_is_clear(a, b)`: Welch's t on energy per unit; true when the 95% CI of the difference
  excludes zero.
- `pool(trials) -> MeasurementResult`: the pooled result described above. Latency samples are kept
  within `MAX_STORED_LATENCIES`, with a fixed-seed sample when they exceed it.
- `HIGH_VARIATION_CV = 0.10`: a coefficient of variation of energy per unit above 10% is flagged.

**Reports, `core/report.py`.** Everything new appears only when trials > 1, so single-trial reports stay
byte-identical.
- **CSV:** `trials`, plus `<metric>_std`, `<metric>_ci95_low` and `<metric>_ci95_high` for each metric
  in `variant_stats`.
- **JSON:** per variant, `"trials": [summary per trial]` and `"statistics": {metric: {n, mean, std,
  ci95_low, ci95_high, cv}}`.
- **Interpretation:**
  - A `## Repeatability` section with a table per variant: energy per unit as mean ± CI, CV, and a flag.
  - When any variant's CV is above 10%, the "Can you trust them?" section adds a warning: "Run-to-run
    variation is high (CV 14% for batch=1); use a longer minimum time or more trials."
  - The comparison and INT8 verdicts use `difference_is_clear` instead of the 5% rule, e.g. "about the
    same energy (the difference is within run-to-run variation)". The percentages are still shown.
  - "Settings used" adds a "Trials" row.
- **Measures (AISC and CLI):** scores come from the pooled result; names, units, directions and
  dimensions are unchanged. AISC's `Measure` has no field for uncertainty, so the intervals are in the
  CSV, JSON and report.

**Frontends.**
- AISC form: `trials: int = 1` (1–10), "Trials". The plugin passes it to `measure_variants`, and progress
  uses trials × variants steps.
- CLI: `--trials` (default 3). The table shows each energy value as mean ± CI half-width when
  trials > 1.

## Files that change

| File | Change |
|---|---|
| `core/stats.py` | new: `TrialStats`, t table, `variant_stats`, `difference_is_clear`, `pool`, `HIGH_VARIATION_CV` |
| `core/result.py` | `VariantOutput.trials`; `measurement` is the pooled result |
| `core/run.py` | `trials=` with interleaved order; build once and score once per variant |
| `core/report.py` | statistics in CSV/JSON; Repeatability section; high-variation warning; Welch-based verdicts; Trials setting |
| `core/__init__.py` | export the new names |
| `frontends/aisc_form.py`, `frontends/aisc_plugin.py` | "Trials" field (default 1), passed through; progress over all steps |
| `frontends/cli.py` | `--trials` (default 3); mean ± CI in the table |
| `tests/` | stats (vs SciPy), interleaving and pooling, reports with trials, CLI end to end (R7) |
| `README.md`, `docs/ARCHITECTURE.md`, `docs/sdlc/intent.md` | trials and variance; code map; mark the "default trials" open question as decided |

## Order of work

One commit each. Tests, ruff, `contract_snapshot.py --check`, the 18 golden reports and the 214 golden
measures pass after every commit. The user commits; I suggest messages as subject plus body.

1. **Statistics.** `core/stats.py` with its tests: the t table against SciPy, mean/std/CI on known data,
   Welch on clear and unclear differences, pooling sums and the latency cap.
2. **Trials in runs.** `measure_variants(trials=)`, interleaved; `VariantOutput.trials` and pooled
   `measurement`. Tests: order A B C A B C, build once, score once, pooled totals equal the sums.
3. **Reports.** Statistics in CSV and JSON, Repeatability, the high-variation warning, Welch-based
   verdicts, the Trials setting; all only when trials > 1. Golden outputs are unchanged.
4. **Frontends and docs (R7 end to end).** AISC "Trials" field (default 1) and progress; CLI `--trials`
   (default 3) and the table; README, ARCHITECTURE, intent; a CLI end-to-end test with 3 trials.

## Risks

| Risk | Mitigation |
|---|---|
| AISC results change | Default 1 trial, where the pooled result *is* the single trial and every new output is skipped. Contract test, golden reports and golden measures after every commit |
| Pooled values and trial means differ slightly (pooled is weighted by units) | The report labels them: headline values are "over all trials", the statistics describe the spread between trials |
| A t table error skews the intervals | Tested against `scipy.stats.t.ppf` for every df in the table |
| Few trials give wide intervals, so "no clear difference" is common | Intended: it's honest. The report says so and suggests more trials or a longer minimum time |
| A run takes trials × longer | CLI default 3 is documented and `--trials 1` is a quick check; AISC defaults to 1 |
| Form schema change in AISC | Adds a field with a default; existing saved configs validate unchanged. The backend must be restarted (plugin cache), as with every plugin change |

## Proof

- **R7:** `tests/test_cli.py` runs the example with `--trials 3`. It checks:
  - the CSV has `trials` = 3 and `energy_uj_per_inference_std` / `_ci95_low` / `_ci95_high`;
  - the JSON has `statistics` and 3 `trials` per variant;
  - the report has `## Repeatability`.

  A report test with synthetic trials checks that a CV above 10% gives the high-variation warning and one
  below doesn't.
- **Statistics:** the t table matches SciPy; mean, std and CI are correct on known values; Welch says
  "clear" for well-separated samples and "not clear" for overlapping ones.
- **Interleaving:** builds, measurement order and scoring counts are checked with recording variants.
- **R2:** the contract test, 18 golden reports and 214 golden measures are identical after every commit
  (all single-trial). With the form's default, `run_local.py` gives the same rows.
- `uv run pytest`, `uv run ruff check . && uv run ruff format --check .` pass.
