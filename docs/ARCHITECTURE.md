# Architecture: Inference Energy & Carbon Footprint plugin

This plugin (`energy-footprint`) for the AISC platform measures how much energy an ONNX model uses to
make predictions on a test dataset, and how much CO2 that energy causes. It can also measure an INT8
quantized copy of the model, so you can see whether quantization saves energy and what it costs in
accuracy.

The same package has a second plugin, **LLM Energy & Carbon Footprint**, for an LLM behind an
OpenAI-compatible endpoint ([section 9](#9-the-llm-plugin)). Sections 2-6 describe the ONNX plugin; both
share the measurement core, the carbon-intensity resolution, the project settings and the monitoring
export.

It builds on the idea in the thesis prototype
[energy-aware-logging-mechanism](https://github.com/neokol/energy-aware-logging-mechanism)
(CodeCarbon around ONNX inference, FP32 vs INT8), repackaged as a standard AISC evaluation plugin.

- [1. Where the plugin sits in AISC](#1-where-the-plugin-sits-in-aisc)
- [2. Inputs](#2-inputs)
- [3. The process, step by step](#3-the-process-step-by-step)
- [4. Outputs](#4-outputs)
- [5. Measured or estimated?](#5-measured-or-estimated)
- [6. Carbon intensity](#6-carbon-intensity)
- [7. Code map](#7-code-map)
- [8. Limitations](#8-limitations)
- [9. The LLM plugin](#9-the-llm-plugin)

---

## 1. Where the plugin sits in AISC

The plugin is a plain Python package. AISC finds it in the plugin folder (`PLUGIN_PATH`) or the package
registry. The **backend** imports it to show the plugin's form and charts. The **eval worker** runs the
actual measurement in an isolated virtual environment inside the eval container.

```mermaid
flowchart LR
    user([User in the webapp])
    subgraph AISC["AISC platform"]
        webapp[Webapp]
        backend["Backend<br/>(lists plugins, builds forms,<br/>shows results)"]
        storage[("Storage<br/>MinIO")]
        subgraph eval["Eval container (Linux)"]
            worker["Eval worker"]
            runtime["plugin_runtime.py<br/>(isolated venv)"]
            plugin["energy-footprint<br/>plugin"]
        end
    end
    user --> webapp --> backend
    backend -- "start evaluation" --> worker
    storage -- "model.onnx + dataset" --> worker
    worker --> runtime --> plugin
    plugin -- "measures.json<br/>+ report files" --> worker
    worker -- "results" --> backend
    worker -- "report files" --> storage
```

**The plugin always runs in Linux**, inside the eval container, whatever the host OS is. That matters
for whether energy can be *measured* or only *estimated* (see [section 5](#5-measured-or-estimated)).

---

## 2. Inputs

The plugin needs three kinds of input. You attach them on different screens of the webapp.

### 2.1 Evaluation inputs (files attached to each evaluation)

| Name | Type | Format | Required | Notes |
|---|---|---|---|---|
| `model` | MODEL | `.onnx` | yes | Tabular model. It takes either **one 2-D tensor** with all feature columns, or **one input per column** (inputs matched to columns by name, with `-` and spaces read as `_`). |
| `test-dataset` | DATASET | `.csv` or `.parquet` | yes | Feature columns, plus an optional target column. |

### 2.2 Evaluation config (form shown for each evaluation)

How to choose the values, with recipes, is in the README section *Choosing the settings*. Each field
also has a description in the form, and the report lists the values each run used.

| Field | Default | Meaning |
|---|---|---|
| `target_feature` | none | Ground-truth column. It is taken out of the model inputs, and when set, model quality is reported. Picked from a dropdown once the dataset has been parsed. |
| `task_type` | `auto` | `classification` (accuracy) or `regression` (R²). `auto` guesses from the target values. |
| `compare_int8` | `true` | Also measure a dynamically quantized INT8 copy of the model. |
| `warmup_runs` | 3 | Passes that run *before* measuring starts, so caches and lazy setup don't skew the numbers. |
| `repetitions` | 10 | Minimum number of measured passes over the dataset. |
| `min_duration_seconds` | 5 | Minimum measurement time. Passes repeat until **both** this time and `repetitions` are reached, because very short runs give unreliable energy readings. |
| `batch_size` | 0 | Rows per `session.run` call. 0 means the whole dataset in one batch. Energy per inference depends strongly on it. |
| `contention_threshold_pct` | 10 | Energy and latency results are marked unreliable (error, `contention = true`) when other work uses more than this % of the machine's CPU. |
| `idle_baseline_seconds` | 10 | The idle machine's power is read this long before the first variant; energy is reported above it and gross. Measuring is always in CodeCarbon's `machine` mode (CPU package + RAM). |
| `country_iso_code` | none | Overrides the project's country for this evaluation (3-letter code, e.g. `GRC`). |
| `carbon_intensity_g_per_kwh` | none | Overrides the carbon intensity for this evaluation. |
| `send_to_monitoring` | `true` | Sends one event per variant to the project's monitoring endpoint, when one is set. |
| `model_name`, `dataset_name` | none | Names used in the monitoring events; default: content fingerprints. |

### 2.3 Project settings (set once per project, all optional)

AISC doesn't let plugins add help text to these, so each label says it is optional and which value
type to create. They appear as dropdowns under *Project Configuration* on the plugin's config page.
A dropdown lists only the project's values of the matching category and type, created under
**Settings → Configuration data → Variables / Secrets → Add config**. The plugin description explains
this flow ("How to fill in this page").

| Key | Kind | Used for |
|---|---|---|
| `energy_country_iso_code` | variable | Country used for the country-average carbon intensity. Default `LUX`. |
| `energy_region` | variable | Region within the country. CodeCarbon only has regional data for the USA, Canada and the Nordic countries. |
| `energy_carbon_intensity_g_per_kwh` | variable | Your grid's carbon intensity, e.g. looked up on [Electricity Maps](https://app.electricitymaps.com). |
| `electricity_maps_zone` | variable | Electricity Maps zone for live data, e.g. `LU`, `GR`, `DE`. |
| `electricity_maps_api_token` | **secret** | Turns on live carbon intensity. Only works if the sandbox has internet access. |
| `monitoring_endpoint_url` | variable | Where results are sent, e.g. an OpenTelemetry Collector webhook (`…/v1/sandbox-results`). |
| `monitoring_api_key` | **secret** | Sent as the `X-Api-Key` header; never logged or stored in artifacts. |
| `energy_pue` | variable | Data-centre PUE (Power Usage Effectiveness: total facility power divided by IT power). Default 1.0. |
| `energy_cpu_power_watts` | variable | Your CPU's real power draw in watts. Used only when no hardware meter can be read, to improve the estimate. |

---

## 3. The process, step by step

```mermaid
sequenceDiagram
    autonumber
    participant R as plugin_runtime
    participant P as InferenceEnergyPlugin
    participant CI as core.carbon
    participant V as OnnxVariant
    participant M as core.measure
    participant CC as CodeCarbon
    participant ORT as onnxruntime

    R->>P: set_input_content(model, dataset)
    R->>P: evaluate(config)
    P->>P: validate config, split features / target
    P->>CI: resolve_intensity(user value, token, zone)
    CI-->>P: source + value (or country average)
    opt compare_int8
        P->>ORT: quantize_dynamic(model) gives INT8 copy
    end
    loop for each variant (fp32, int8)
        P->>V: build()
        V->>ORT: create session, build_feeds(dataset)
        V-->>P: OnnxWorkload
        P->>M: measure(workload, settings)
        M->>ORT: warm-up passes (not measured)
        M->>CC: tracker.start()
        loop until repetitions AND min duration reached
            M->>ORT: run every batch, time each one
            M-->>R: progress (at most every 0.5 s)
        end
        M->>CC: tracker.stop()
        CC-->>M: energy (CPU, RAM, GPU), emissions, hardware info
        M-->>P: MeasurementResult (+ measurement mode)
        opt target set
            P->>ORT: workload.predict() once, compute accuracy or R²
        end
    end
    P-->>R: upload energy_summary.csv, energy_report.json
    R->>P: export_metrics(output)
    P-->>R: list of Measures, saved as measures.json
```

In words:

1. **Load inputs.** The model bytes are kept, so an INT8 copy can be made from them. The dataset is
   read as CSV or Parquet.
2. **Prepare the data.** The target column (if set) is removed from the features. Columns are mapped onto
   the model's ONNX inputs and cast to the right types.
3. **Choose the carbon intensity** that turns kWh into CO2 ([section 6](#6-carbon-intensity)).
4. **Build the variants.** `fp32` is the model as uploaded. `int8` is a dynamically quantized copy
   (skipped, with a log message, if quantization fails).
5. **Measure each variant.**
   - Warm-up passes run first and are not measured.
   - A CodeCarbon tracker is started.
   - Passes over the dataset repeat until both the minimum number of passes and the minimum time are
     reached. Each batch is timed for the latency figures.
   - The tracker is stopped. The plugin records CodeCarbon's energy figures and how they were
     obtained ([section 5](#5-measured-or-estimated)), and measures CPU utilization from the
     process's CPU time.
   - It also measures the **whole machine's** CPU use over the same window. The difference is load
     from other work. If it is above the contention threshold, the affected results get an error,
     are marked `contention = true`, and a warning is logged
     ([section 4.5](#45-running-next-to-other-plugins)).
6. **Score quality.** If a target is set, the model predicts once and accuracy or R² is calculated.
   This happens *outside* the measured part.
7. **Upload the report files** and **export the metrics**.

---

## 4. Outputs

### 4.1 Metrics (shown on the results page)

Each variant gets one value per metric. Per-inference values are the fair way to compare
variants, because they may complete different numbers of passes in the same time.

| Metric | Unit | Better | How it's calculated |
|---|---|---|---|
| Energy Consumed | Wh | lower | CodeCarbon total energy over all measured passes (× PUE) |
| **Energy per Inference** | µJ | lower | energy ÷ (passes × rows) |
| CPU / RAM / GPU Energy | Wh | lower | CodeCarbon breakdown (GPU only if a GPU was tracked). RAM is estimated from RAM size, not measured. |
| CO2 Emissions | mg CO2eq | lower | energy × carbon intensity |
| **Emissions per Inference** | ng CO2eq | lower | emissions ÷ inferences |
| Mean / P95 Latency | ms | lower | time per batch |
| Throughput | rows/s | higher | inferences ÷ total inference time |
| Average Power | W | lower | energy ÷ duration |
| CPU Utilization | percent | — | process CPU time ÷ (duration × CPU count) |
| Background CPU Load | percent | lower | machine CPU use − this process's CPU use, over the measurement window |
| Carbon Intensity | g CO2eq/kWh | — | the intensity actually used |
| Model Quality | — | higher | Accuracy or R² (only when a target is set) |
| Energy Savings vs FP32 | percent | higher | (FP32 − INT8) energy per inference ÷ FP32 × 100 (INT8 only) |
| Quality Delta vs FP32 | — | higher | INT8 quality − FP32 quality (INT8 only) |
| Reliable Measurements | % (0-1) | higher | share of variants with background CPU load under the contention threshold. One value for the whole run, no `variant`. |

**Why these units.** They are chosen so typical values land between about 0.1 and 1000, because
the AISC results table rounds to three decimals and chart axes cut off long labels. For example, a
small tabular model uses a few µJ and well under 1 ng CO2eq per inference. Percentages use the unit
`percent` rather than `%`: the AISC KPI card treats `%` values of 1 or less as fractions and would
show −25.3 as −2530%. *Reliable Measurements* is the exception: it is a 0-1 fraction with unit `%` on
purpose, so the card shows it as a percentage and colours it green, amber or red. The JSON and CSV
reports keep CodeCarbon's own units (kWh, kg).

### 4.2 Dimensions (attached to every metric value)

| Dimension | Values | Meaning |
|---|---|---|
| `variant` | `fp32`, `int8` | Which model copy the value belongs to |
| `measurement_mode` | `measured-rapl`, `measured-powermetrics`, `measured-windows-emi`, `measured-power-gadget`, `estimated-tdp`, `estimated-user-power` | How the energy was obtained ([section 5](#5-measured-or-estimated)) |
| `intensity_source` | `user`, `electricity-maps-live`, `country-average` | Where the carbon intensity came from ([section 6](#6-carbon-intensity)) |
| `contention` | `true`, `false` | Whether other work competed for the CPU during measurement ([section 4.5](#45-running-next-to-other-plugins)) |

Metric values affected by contention also get an **error** text (the AISC table's Error column), e.g.
"Unreliable: other work used 29% of the machine's CPU while measuring fp32 (threshold 10%)".

### 4.3 Charts

- Bar charts with FP32 and INT8 side by side:
  - background CPU load, shown first, with the contention threshold in its description;
  - energy per inference;
  - emissions per inference;
  - latency;
  - throughput;
  - model quality (if a target is set);
  - INT8 energy savings (if INT8 is enabled).
- A table with all metrics.

### 4.4 Report files (saved to storage with the evaluation)

| File | Contents |
|---|---|
| `results_interpretation.md` | Plain-language explanation of the run, rendered by AISC: reliability, the INT8 verdict, per-inference values scaled to a billion predictions, how energy and emissions were obtained, and how to read each chart. Built by `core/report.py`. |
| `energy_summary.csv` | One row per variant with every summary figure. Easy to open in a spreadsheet. |
| `energy_report.json` | Everything in the CSV, plus every batch latency and the hardware/environment details (OS, CPU model, RAM, country, PUE, CodeCarbon version). Useful for audit and reproducibility. |

### 4.5 Running next to other plugins

An AISC evaluation can contain several plugins. Each gets its own inputs and runs in its own process.
**Plugins cannot read each other's results.**

- **Full model metrics.** Pair this plugin with the Classification / Regression Performance plugin on
  the same model and dataset to get precision, recall, F1, calibration and so on. This plugin keeps
  only one quality number, because it is the only one that sees the INT8 copy and so the only one that
  can report the INT8 quality trade-off.
- **Run it in a separate evaluation.** The eval worker starts the plugins of one evaluation as a
  parallel group (Celery's default concurrency is one slot per CPU core), so they compete for the CPU:

```mermaid
flowchart LR
    subgraph eval["One evaluation"]
        direction TB
        e["energy-footprint<br/>measuring"]
        p["performance plugin<br/>computing metrics"]
    end
    cpu[("Same CPU")]
    e --> cpu
    p --> cpu
    cpu -. "extra load<br/>skews energy + latency" .-> e
```

The same applies to **other evaluations running at the same time**: they share the eval worker and
the CPU. In one test, a parallel evaluation turned a 14% INT8 energy saving into −163%. This
sensitivity shows that the plugin really responds to CPU load, but users can't see it unless they are
told.

To make this visible, the plugin compares the whole machine's CPU use with its own over the
measurement window. The difference is reported as **Background CPU Load**. Above the contention
threshold (default 10%):

| Where | What the user sees |
|---|---|
| KPI cards | **Reliable Measurements** below 100%, amber or red |
| First chart | **Background CPU Load (%) - check first**, per variant |
| Results table | **Error** ticked on the affected energy, emissions, latency and throughput values (and on *Energy Savings vs FP32* if either variant was affected), with the load that caused it. AISC hides KPI cards with errors, so an unreliable savings figure is not shown as a headline. |
| Dimensions | `contention = true` on that variant's values |
| Log | a warning with the load and the threshold |

Model quality, carbon intensity, CPU utilization and the background load itself are never marked,
because they don't depend on other work.

| Where it runs | What "machine" means | Typical idle background |
|---|---|---|
| Inside AISC (eval container) | The container's Linux host or VM. On Docker Desktop this excludes macOS/Windows apps. | Low |
| `scripts/run_local.py` on a desktop | The whole desktop, including the browser, window server and so on | Often 10-25%: raise the threshold |

---

## 5. Measured or estimated?

CodeCarbon reads real energy counters when it can, and otherwise estimates energy from CPU load and the
CPU's rated power (TDP: the power the chip is designed to draw under load). Because the plugin runs
inside a Linux container, the host OS decides which happens:

```mermaid
flowchart TD
    start([Tracker starts]) --> rapl{"RAPL counters readable?<br/>/sys/class/powercap"}
    rapl -- yes --> measured["measured-rapl"]
    rapl -- no --> forced{"energy_cpu_power_watts<br/>project setting?"}
    forced -- yes --> user["estimated-user-power<br/>CPU load × your wattage"]
    forced -- no --> tdp["estimated-tdp<br/>CPU load × rated TDP"]
    start --> gpu{"NVIDIA GPU visible?"}
    gpu -- yes --> nvml["GPU energy measured (NVML)"]
```

| Host | What the container sees | Result |
|---|---|---|
| Linux, with `deploy/docker-compose.energy.yml` | Intel/AMD RAPL counters | `measured-rapl` |
| Linux, without it | Nothing: Docker hides `/sys/devices/virtual/powercap` by default | `estimated-tdp` |
| Linux, with the NVIDIA Container Toolkit and `deploy/docker-compose.energy-gpu.yml` | NVML | GPU energy measured |
| macOS / Windows (Docker Desktop) | A Linux VM with no hardware counters (on Apple Silicon also x86 emulation, because AISC pins the worker to `linux/amd64`) | `estimated-tdp` (or `estimated-user-power`) |

Two notes:
- A configured CPU wattage is **ignored when RAPL is readable**, because forcing a wattage would
  turn off the real counter in CodeCarbon.
- Estimates still give meaningful **comparisons between variants**, since both variants are estimated
  the same way. The absolute kWh figures are less certain.

---

## 6. Carbon intensity

Emissions = energy × carbon intensity (gCO2eq per kWh of electricity). The plugin uses the first source
available, in this order:

```mermaid
flowchart TD
    a{"Intensity set in the evaluation form<br/>or the project settings?"}
    a -- yes --> user["user<br/>your value"]
    a -- no --> b{"Electricity Maps token<br/>and zone configured?"}
    b -- yes --> c{"Live lookup succeeds?<br/>(5 s timeout)"}
    c -- yes --> live["electricity-maps-live"]
    c -- "no / offline" --> avg
    b -- no --> avg["country-average<br/>CodeCarbon's yearly average<br/>for the country (works offline)"]
```

- To use a precise value without internet access, look up your region on
  [Electricity Maps](https://app.electricitymaps.com) (or ENTSO-E / EEA for the EU) and enter it as
  the project's carbon intensity.
- The live lookup is done by the plugin itself, not by CodeCarbon, so `intensity_source` always
  shows the source that was actually used.

---

## 7. Code map

```
src/energy_footprint/
├── __init__.py              exports InferenceEnergyPlugin
├── core/                    how we measure: no ONNX or AISC imports (enforced by tests/test_core_boundary.py)
│   ├── measure.py           Workload protocol; PassRunner (warm-up, timed passes); CodeCarbon tracker, mode and
│   │                        contention; idle_baseline() for work in another process
│   ├── estimate.py          estimate(): timed passes without a tracker, energy from a model; llm_energy_wh()
│   │                        (EcoLogits); results labelled estimated-per-<unit> with their basis
│   ├── result.py            MeasurementResult, VariantOutput, EvaluationOutput, unit constants
│   ├── carbon.py            carbon intensity resolution, Electricity Maps lookup, country average without a tracker
│   ├── quality.py           QualityMetric protocol; Accuracy, R2, TaskQuality, MetricFunction; QualityResult
│   ├── export.py            monitoring events (one per variant) and send_events(): POST with X-Api-Key, never raises
│   ├── measures.py          METRICS and measure_rows(): the measures as rows (AISC names them "Model Quality",
│   │                        the CLI by each metric), contention errors, Reliable Measurements;
│   │                        PER_UNIT_METRICS and per_unit_measure_rows() for per-token / per-request runs
│   ├── run.py               measure_variants(): build, measure and score each variant in turn; Comparison
│   └── report.py            energy_summary.csv, energy_report.json, results_interpretation.md (INT8 verdict,
│                            comparison of any variants, unit wording)
├── adapters/                what we measure: model libraries inside functions only, no AISC (same test)
│   ├── onnx_tabular.py      DataFrame → ONNX feeds, batching, OnnxModel and its INT8 copy,
│   │                        OnnxWorkload (one unit = one predicted row), OnnxVariant ("fp32", "int8")
│   ├── callable.py          any Python function as a workload: CallableVariant(name, fn, data, ...)
│   └── openai_chat.py       an LLM behind an OpenAI-compatible endpoint: one request per prompt, output tokens
│                            from `usage`; {{column}} prompt templates, built-in prompts, model-size guess
└── frontends/               where it runs
    ├── aisc_plugin.py       the AISC ONNX plugin: inputs, form logic, evaluate, metrics, charts
    ├── aisc_llm_plugin.py   the AISC LLM plugin: llm + prompts inputs, estimate or measure, metrics, charts
    ├── aisc_settings.py     project settings shared by both plugins, their checks, the monitoring send
    ├── aisc_form.py         Pydantic config model behind the ONNX evaluation form
    ├── aisc_llm_form.py     Pydantic config model behind the LLM evaluation form
    ├── aisc_inputs.py       AISC input providers: CSV / Parquet → DataFrame, ONNX bytes → OnnxModel
    └── cli.py               standalone runner: `energy-footprint measure file.py:variants` (no AISC imports);
                             writes the three reports and measures.json
examples/
└── sklearn_batch_sizes.py   a scikit-learn model at three batch sizes, with Accuracy and a custom metric
scripts/
├── make_sample_data.py      sample MLP models (classification, regression) + held-out CSVs
├── run_local.py             runs the plugin like the eval worker and prints a results table
├── demo.py                  three-stage demo: clean FP32 vs INT8, under CPU load, carbon intensity sources
├── contract_snapshot.py     records the AISC contracts (measure names, units, dimensions, report structure)
├── fake_openai_server.py    a local OpenAI-compatible endpoint for tests, the LLM contract and demos
└── check_power_meters.py    shows which power meters are visible (stdlib only; run in the eval worker)
deploy/
├── docker-compose.energy.yml      AISC override: expose CPU energy counters (RAPL) on Linux hosts
├── docker-compose.energy-gpu.yml  AISC override: expose NVIDIA GPUs (NVML)
└── docker-compose.ollama.yml      AISC override: an Ollama LLM server next to the eval worker (measured LLM runs)
tests/                       pytest suite (uses the sample-data generator)
├── contract/baseline.json   the ONNX plugin's AISC contract that tests/test_contract.py checks against
└── contract/llm_baseline.json  the LLM plugin's contract, built against the fake endpoint
```

**Import rule:** the backend imports the plugin only to list it and build its forms, and it doesn't
install the plugin's dependencies. So numpy, pandas, onnxruntime, CodeCarbon and requests are imported
**inside functions**, never at module level. In `core/` and `adapters/`, `tests/test_core_boundary.py`
checks this.

**Core, adapters, frontends:** `core/` measures any `Workload` (`unit`, `prepare()`, `batches()`,
`run(batch)` returning the units done), built by a `Variant` (`name`, `build()`). An adapter turns a kind
of model into variants: ONNX (`adapters/onnx_tabular.py`) and any Python function
(`adapters/callable.py`). A frontend runs core and adapters somewhere: the AISC plugin and the CLI, both
through `core.run.measure_variants()`.

Batch latencies: the exact count and total are always kept, and at most 100,000 individual latencies
(a fixed-seed random sample past that), so very fast workloads don't produce huge reports. Mean latency
and throughput use the exact totals; P95 is estimated from the sample when there is one. AISC finds the plugin through the package root
(`energy_footprint.InferenceEnergyPlugin`), so the frontend's module path is free to change. The plan
for the framework is in `docs/sdlc/`.

`energy_footprint.core` exports the function `measure`, which hides the submodule of the same name
from `from energy_footprint.core import measure` and `import energy_footprint.core.measure as x`. Use
`from energy_footprint.core.measure import ...` for the module's other names.

---

## 8. Limitations

- **Tabular ONNX models only.** Image or text models (4-D tensors, tokenizers) are not supported yet.
- **CPU-focused.** The plugin uses the CPU build of onnxruntime. GPU energy is only counted if
  CodeCarbon sees an NVIDIA GPU, and inference itself still runs on the CPU.
- **Estimates on Docker Desktop.** See [section 5](#5-measured-or-estimated).
- **Contention is detected, not prevented.** The plugin can't stop other work, such as other plugins
  or other evaluations, from running at the same time. It only flags the results
  ([section 4.5](#45-running-next-to-other-plugins)).
- **Process tracking is approximate.** `process` mode splits machine power by the process's CPU
  share. Background load on the host still affects the results.
- **Dynamic INT8 is not always faster.** For small models the per-call activation quantization can
  cost more than it saves (seen on Apple Silicon: INT8 used about 2× the energy of FP32).

---

## 9. The LLM plugin

`LlmEnergyPlugin` ("LLM Energy & Carbon Footprint") measures an LLM behind an OpenAI-compatible endpoint
per **output token** (or per request). Plan: `docs/sdlc/plan-r9-llm.md`.

**Inputs.**
- `llm`: an AISC LLM component. The worker passes its `endpoint_url`, the `model` picked for the run, and
  the name of the project Secret holding its key, `secret_key`. The plugin reads the key with
  `get_secret(secret_key)` and sends it only in the `Authorization` header to that endpoint.
- `prompts` (optional): a dataset whose columns fill the *Prompt Template* (`{{column}}`); without it,
  20 built-in generic prompts.

**Measured or estimated: the user decides** with *Where the Model Runs*. The plugin can't tell from a URL
where a model runs, and it never labels a run measured unless the user said so.

```mermaid
flowchart TD
    start([evaluate]) --> warm["warm-up requests (not measured)"]
    warm --> loc{"Where the Model Runs"}
    loc -- "remote (default)" --> est["core.estimate: send every prompt, time each request;<br/>energy per request from EcoLogits<br/>(or the user's Wh per 1000 tokens)"]
    est --> elab["estimated-per-token<br/>+ estimate_basis"]
    loc -- same_machine --> idle["core.measure.idle_baseline:<br/>machine CPU and power, no requests"]
    idle --> meas["core.measure in machine mode:<br/>CodeCarbon over the requests;<br/>contention from the idle baseline"]
    meas --> mlab["measured-* / estimated-tdp<br/>+ idle figures"]
    elab --> out([measures, 3 reports, monitoring event])
    mlab --> out
```

**The estimate** (`core/estimate.py`, after
[EcoLogits](https://ecologits.ai/latest/methodology/llm_inference/)):

- GPU energy per output token: α·e^(β·B)·P + γ, in Wh, with P the active parameters in billions and the
  batch B = 64.
- GPUs: enough NVIDIA H100 80GB to hold 1.2 × P × 2 bytes, rounded up to a power of two.
- Server without GPUs: 1.2 kW shared by 8 GPUs and the batch, over the generation time. That time is the
  measured request latency, capped by EcoLogits' latency model, because the latency also contains
  network and queueing time.
- Request energy: PUE (1.2) × (server energy + GPUs × GPU energy).

The size comes from the form or from an unambiguous model name (`llama3.2:3b` → 3). Otherwise the run asks
for it. The carbon intensity is the user's or live value, else CodeCarbon's country average.

**Why the idle baseline.** In machine mode the LLM server is another process, so "machine minus this
process" would count the server's own work as background load. The plugin reads the idle machine first,
judges contention on that, and subtracts the idle power: energy is reported above idle and gross. The
gross energy covers the CPU package and RAM of the machine, so it includes every other process; the report
says what share is idle draw.

**Outputs.** Per-unit measures from `core/measures.py` `PER_UNIT_METRICS`:
- Energy per Token (J) and Emissions per Token (µg CO2eq);
- latency per request (s);
- throughput (tokens/s);
- request and token counts;
- measured runs only: Gross Energy Consumed, Gross Energy per Token, Average Power, Idle Baseline Power,
  Background CPU Load and Reliable Measurements.

The interpretation report opens estimated runs with "Estimated, not measured" and the method's inputs. The
monitoring export sends one event with `unit` `token` or `request`, per-unit metric keys and
`estimate_basis`.

**Secrets.** The LLM key is never sent anywhere but the LLM endpoint. When the project points the
monitoring key or the Electricity Maps token at the same secret, that service gets nothing and the report
says why.

**Limitations.**
- Non-streaming requests only, so no time to first token.
- One model per run.
- No answer quality: use the LLM Evaluation plugin on the same prompts.
- GPU energy of a local server is counted only if CodeCarbon sees the GPU (NVML).

