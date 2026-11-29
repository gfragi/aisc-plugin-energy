# Spec: measurement framework

Derived from `intent.md`. Status: draft, 2026-10-30.

## Design

Separate **how we measure** (core) from **what we measure** (adapters) and **where it runs**
(front-ends).

```
src/energy_footprint/
  core/            # no onnxruntime, no aisc_plugin_interface imports
    measure.py       measure(workload, settings) -> MeasurementResult
    result.py        MeasurementResult, per-unit metrics
    carbon.py        carbon-intensity resolution
    report.py        energy_summary.csv, energy_report.json, results_interpretation.md
    quality.py       QualityMetric protocol + accuracy / R² defaults
  adapters/
    onnx_tabular.py  feeds, batching, fp32 / int8 Variants
    callable.py      any Python function as a Workload
  frontends/
    aisc_plugin.py   InferenceEnergyPlugin: core + onnx adapter
    cli.py           standalone runner
```

### Interfaces

```python
from typing import Any, Iterable, Protocol


class Workload(Protocol):
    unit: str  # "inference", "enrolment", "search", "token"

    def prepare(self) -> None: ...  # load model, warm caches; not measured
    def batches(self) -> Iterable[Any]: ...
    def run(self, batch: Any) -> int: ...  # do the work, return units completed


class Variant(Protocol):
    name: str  # "fp32", "int8", "gallery=10k", "tabpfn"

    def build(self) -> Workload: ...


class QualityMetric(Protocol):
    name: str  # "Accuracy", "R²", "FNMR@FMR=1e-4", "Rank-1"

    def score(self, workload: Workload) -> float: ...  # outside the measured window
```

`measure()` keeps today's method unchanged: warm-up outside the tracker; repeat until both
`repetitions` and `min_duration_s` are reached; CodeCarbon at 0.5 s sampling; process and machine CPU
time for contention; measurement-mode and intensity-source labelling. The only change in the loop is
`session.run(...)` becoming `units += workload.run(batch)`; per-inference metrics become per-unit.
"Functional unit" follows the SCI specification (ISO/IEC 21031:2024).

## Requirements and acceptance

| # | Requirement | Accepted when |
|---|---|---|
| R1 | Core is independent of ONNX and AISC | A test fails if `core/` imports `onnxruntime` or `aisc_plugin_interface` |
| R2 | AISC behaviour unchanged | `scripts/demo.py` and `run_local.py` outputs match the baseline in measure names, units, dimensions and report files (values differ only by measurement noise) |
| R3 | Any callable can be measured | A non-ONNX model (scikit-learn or TabPFN on synthetic data) is measured end to end via the CLI and produces the three report files |
| R4 | Very fast operations are measured correctly | A microsecond-scale dummy workload reaches the minimum duration and reports a plausible per-unit energy |
| R5 | Variants are general | A run with three variants (e.g. batch sizes) reports all three; FP32/INT8 is one instance |
| R6 | Quality is pluggable | A custom metric appears by its own name in measures, CSV, JSON and the interpretation report |
| R7 | Run-to-run variance is reported | With `trials=n`, mean, std and 95% CI are reported per metric, and high variance is flagged in the interpretation report |
| R8 | AISC results reach an external monitoring system | With a project endpoint set, an evaluation sends one event per variant (shared run ID, `X-Api-Key`); a failed send keeps the evaluation; the key is never logged or stored; without an endpoint nothing changes |
| R9 | LLMs can be evaluated in AISC | An AISC LLM input is measured: an endpoint on the same machine with CodeCarbon energy (CPU package + RAM, labelled by `measurement_mode`), a remote endpoint with latency, tokens and a per-token energy estimate labelled as such |
| R10 | One energy boundary, gross and above idle | Every measured run uses CodeCarbon's machine mode and an idle read; energy and emissions are reported above idle under the existing names and gross under new *Gross Energy* measures; monitoring events carry each variant's own window; labels say "estimated" where no hardware counter was read |

## Order (one plan.md and one PR per step)

1. Extract core (R1, R2).
2. ONNX as the first adapter; plugin moves to `frontends/` (R2).
3. Callable adapter and CLI (R3, R4, R5).
4. Pluggable quality (R6).
5. Repeated trials (R7). Draft plan: `plan-5-trials.md`.
6. Later: adapter discovery via entry points (`energy_footprint.adapters`).
7. Monitoring export from the AISC plugin (R8). Plan: `plan-export.md`. Done.
8. LLM evaluation in AISC (R9). Plan: `plan-r9-llm.md`. Done; checked by hand in the local AISC on 2026-11-23 (results in the plan).
9. One energy boundary, gross and above-idle energy, per-variant event windows (R10). Plan: `plan-r10-energy-boundary.md`.

Out of scope for now: image/text adapters, separate repositories, AISC report format changes, sending
from the CLI.

## References

- SCI specification, functional unit: https://sci.greensoftware.foundation/
- PEP 544, Protocols: https://peps.python.org/pep-0544/
- Entry points: https://packaging.python.org/en/latest/specifications/entry-points/
- MLPerf Power methodology: https://arxiv.org/abs/2410.12032
- CodeCarbon parameters: https://mlco2.github.io/codecarbon/parameters.html
