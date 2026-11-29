# aisc-plugin-energy

**Inference Energy & Carbon Footprint**: an [AISC](https://github.com/lux-ai-factory) evaluation plugin
that measures how much energy an ONNX model uses to make predictions, and how much CO2 that energy causes.

You give it a model and a test dataset. It runs the model over the dataset repeatedly while
[CodeCarbon](https://codecarbon.io) tracks energy, then reports:

- energy and CO2 emissions, total and per inference (µJ and ng CO2eq)
- latency, throughput, power draw and CPU utilization
- model quality (accuracy or R²), if you name the target column
- an **FP32 vs INT8** comparison: whether quantizing the model saves energy, and what it costs in quality

Every result says whether the energy was **measured** by hardware counters or **estimated**, and where the
**carbon intensity** came from. You can always tell how much to trust a number.

A second plugin in the same package, **LLM Energy & Carbon Footprint**, does the same for an LLM behind an
OpenAI-compatible endpoint: energy and CO2 per output token, **measured** when the model runs on the same
machine, **estimated** (and labelled so) when it runs elsewhere. See
[Evaluating an LLM in AISC](#evaluating-an-llm-in-aisc).

Based on the thesis prototype
[energy-aware-logging-mechanism](https://github.com/neokol/energy-aware-logging-mechanism).
For how it works inside, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Quick start (no AISC needed)

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev
uv run python scripts/make_sample_data.py          # sample models + CSVs in datasets/
uv run python scripts/run_local.py datasets/classification_mlp.onnx datasets/classification_test.csv \
    --target target --country GRC
```

`run_local.py` runs the plugin the same way the AISC eval worker does and prints a results table. The
report files and `measures.json` are written to `output/`. Options:

| Option | Meaning |
|---|---|
| `--target COLUMN` | Ground-truth column; turns on the quality metric |
| `--no-int8` | Skip the INT8 comparison |
| `--country GRC` | Country (ISO 3-letter code) for the country-average carbon intensity |
| `--intensity 250` | Use your own carbon intensity in gCO2eq/kWh |
| `--seconds 10` | Minimum measurement time per variant (default 5) |
| `--contention-threshold 30` | Background CPU % above which results are flagged (default 10) |
| `--out DIR` | Output folder (default `output/`) |

You can use your own model and data. The model must be a tabular ONNX model that takes either one 2-D
input with all feature columns, or one input per column (matched to columns by name).

### Demo

```bash
uv run python scripts/demo.py              # about 30 s; add --seconds 10 for steadier numbers
```

It builds a sample model and dataset in memory and runs the plugin in three stages:

1. **Clean comparison.** FP32 vs INT8 energy per inference, latency, throughput and quality, and the
   plugin's verdict.
2. **The same run under background load.** Busy processes on all cores but one simulate another
   evaluation running in parallel. The numbers change, the results are marked unreliable, and the
   verdict becomes provisional. Skip it with `--skip-contention`.
3. **Carbon intensity.** The same model's emissions with the Luxembourg and Greek country averages,
   and with `--live` the live Electricity Maps value:

   ```bash
   export ELECTRICITY_MAPS_API_TOKEN=...   # your Electricity Maps API key
   export ELECTRICITY_MAPS_ZONE=GR
   uv run python scripts/demo.py --live
   ```

The demo uses a 30% contention threshold, because a native run sees the whole desktop's idle load;
AISC uses 10%. The reports of stages 1 and 2 are written to `output/demo/`.

## Measure any Python model (standalone CLI)

For models that aren't ONNX, or that can't leave your machine (scikit-learn, TabPFN, an SDK, a
request to a served model), write a function that returns the variants to compare, and run the CLI.
It uses the same method as the AISC plugin and writes the same three report files, plus
`measures.json`, the measures in the plugin's format. Only the reports need to be shared, not the model
or the data.

```python
# my_variants.py
from energy_footprint.adapters.callable import CallableVariant


def variants():
    model, X = load_my_model_and_test_data()
    return [
        CallableVariant("batch=1", model.predict, X, batch_size=1),
        CallableVariant("batch=64", model.predict, X, batch_size=64),
    ]
```

```bash
uv run energy-footprint measure my_variants.py:variants --seconds 30 --out reports/
uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants   # a ready-made example
```

- **Variants** can differ in anything: batch size, model, precision, gallery size. The report compares
  each with the first and names the one with the lowest energy.
- **Units**: one unit is one item of `data` by default ("inference"). For other work, set `unit` and
  `count`, e.g. `CallableVariant("1:N", search, probes, unit="search")`. The report then says "per
  search". The CSV and JSON keep their usual keys (`energy_uj_per_inference` means "per unit"), and the
  JSON adds `"unit": "search"`.
- **Not measured**: building each variant, its optional `prepare` hook, and the warm-up passes.
- **Options**: `--seconds`, `--repetitions`, `--warmup`, `--contention-threshold` (use 20-30 on a busy
  desktop), `--country`, `--intensity`, `--pue`, `--cpu-power`, `--out`. Live carbon intensity is used
  when `ELECTRICITY_MAPS_API_TOKEN` and `ELECTRICITY_MAPS_ZONE` are set.
- **Very fast functions**: the harness's own work, timing each call, is about 0.3 µs per call on a
  laptop. For a function that takes about 1 µs or less, that overhead is a large share of the measured
  energy. Give each call more work, e.g. a larger `batch_size`.

### Quality metrics

To weigh energy against quality, return a `Comparison` with the metrics to score each variant with.
Metrics run after measuring, so they don't count towards energy.

```python
from energy_footprint.core import Accuracy, Comparison, MetricFunction


def variants():
    model, X, y = load_my_model_and_test_data()
    return Comparison(
        [CallableVariant(f"batch={n}", model.predict, X, batch_size=n) for n in (1, 64)],
        quality=[
            Accuracy(y),  # built in, like R2(y); uses workload.predict()
            MetricFunction("FNMR@FMR=1e-4", my_fnmr, higher_is_better=False, negligible=0.001),
        ],
    )
```

- **Your own metric**: `MetricFunction(name, fn)`, where `fn(workload)` returns a number.
  `workload.predict()` runs the variant's function over all its data, or your code can do its own
  evaluation. Any object with `name` and `score(workload)` works too.
- **Direction and tolerance**: `higher_is_better=False` for error rates such as FNMR. `negligible` is the
  change too small to matter (default 0.01, right for accuracy). The verdicts use both: for FNMR, an
  increase counts as a drop in quality.
- **Several metrics**: the first is the primary one. It fills `quality_metric` / `quality_score` and
  drives the comparison. Each metric appears under its own name in `measures.json`, the extra
  `quality_2_*` CSV columns, the JSON `qualities` list, and the report's "Quality metrics" table.
- **Failures**: a metric that throws is logged and left out of that variant, and the report says so.
  The energy results are kept.

The target file is imported and run like `python my_variants.py`, so only point the CLI at code you trust.

## Using it in AISC

The platform loads plugins from its plugin folder (`PLUGIN_PATH`, `./def_plugins/` by default), which is
mounted into the containers at `/app/plugins`.

**Option A: clone it into the plugin folder**

```bash
cd <aisc>/def_plugins
git clone https://github.com/gfragi/aisc-plugin-energy.git
```

**Option B: keep it elsewhere and bind-mount it** (handy while developing). Add this to your local compose
override, e.g. `docker-compose.local.yml` in the AISC repo:

```yaml
services:
  aisc-backend:
    volumes:
      - /path/to/aisc-plugin-energy:/app/plugins/aisc-plugin-energy
  aisc-eval-worker:
    volumes:
      - /path/to/aisc-plugin-energy:/app/plugins/aisc-plugin-energy
```

Don't use a symlink: Docker doesn't follow links that point outside the mounted folder.

Then start AISC and, in the webapp:

1. Enable **Inference Energy & Carbon Footprint** (package `energy-footprint`) on a project.
2. Optionally, set project-wide values such as your country or carbon intensity. On the plugin's
   config page these appear under **Project Configuration** as dropdowns, which stay empty until the
   project has a value: create one under **Settings → Configuration data → Variables** (or
   **Secrets** for the API token) → **Add config**, with the value type the dropdown label asks for
   (*String* or *Number*). Then pick it in the dropdown. Leaving them all empty is fine; the defaults
   are used.
3. Create an evaluation and attach the **ONNX model** and the **test dataset**. In the config form,
   load the config from the dataset; this fills the target-column dropdown.
4. Run it. Results show as bar charts (FP32 vs INT8) and a table. The report files
   `results_interpretation.md`, `energy_summary.csv` and `energy_report.json` are attached to the
   evaluation.

### Reading the results

Open **`results_interpretation.md`** under *Artifacts* on the results page. AISC renders it as a page
that explains the run in plain language:

- **Can you trust them?** Whether other work skewed the measurement, and what to do about it.
- **Should you use INT8?** The energy, speed and quality differences and a verdict: *INT8 is worth
  it*, *a trade-off*, *keep FP32* or *no clear gain*. The verdict is marked provisional when the run
  was not reliable. Energy differences under 5% count as no clear difference, and quality drops up to
  0.01 as negligible.
- **The numbers at scale.** Per-inference values scaled to a billion predictions, so they are easier
  to grasp.
- **How the numbers were obtained.** Measured or estimated energy, which carbon intensity was used,
  how many passes ran, and a note when the eval worker ran under x86 emulation.
- **Reading the charts.** What each chart shows and how to read it.

## Evaluating an LLM in AISC

Enable **LLM Energy & Carbon Footprint** (same package, `energy-footprint`) on a project. It sends prompts
to an LLM behind an OpenAI-compatible endpoint (OpenAI, vLLM, Ollama, llama.cpp, ...) and reports energy
and emissions per output token (or per request), with latency, throughput and token counts.

1. **Add the LLM.** In the AI System's settings, add a component of type *LLM (OpenAI-compatible
   endpoint)* with its URL, e.g. `http://ollama:11434/v1` or `https://api.openai.com/v1`. If it needs an
   API key, store the key as a project **Secret** and pick that secret on the component. The plugin reads
   it from the Secret and sends it only to that endpoint; it is never shown, logged or stored.
   AISC requires a secret for every LLM component, so for a server without keys (Ollama, a local vLLM)
   store any placeholder, e.g. `ollama`, as a project Secret and pick it.
2. **Create an evaluation**, pick the LLM component and a model (AISC lists the endpoint's models).
3. **Prompts** are optional. Without a dataset, 20 built-in generic prompts are used. With one, *Prompt
   Template* fills `{{column}}` from each row, the same format as the LLM Evaluation plugin, so you can use
   the same dataset for answer quality there.
4. **Choose *Where the Model Runs*:**

| | `remote` (default) | `same_machine` |
|---|---|---|
| When | the endpoint runs elsewhere: a provider, another server | the endpoint runs on the eval worker's machine, e.g. an Ollama container next to it |
| Energy | **estimated** per token with the [EcoLogits](https://ecologits.ai) method, from the model's size | read with CodeCarbon on this machine, after reading the idle machine: CPU package (RAPL) + RAM (estimated). Without RAPL counters (e.g. Docker Desktop) the CPU part is estimated from TDP too, so check `measurement_mode` |
| `measurement_mode` | `estimated-per-token` (or `-per-request`) | `measured-*` or `estimated-tdp`, as for ONNX models |
| You set | *Model Size* if the name doesn't state it (`llama3.2:3b` does), or your own *Energy per 1000 Output Tokens* | *Minimum Measurement Time* (30-60 s for numbers you report) |

**The estimate** follows EcoLogits: per request, the GPU energy for its output tokens on enough NVIDIA H100
80GB GPUs to hold the model (16-bit weights), plus the server's share over the generation time, times a
PUE of 1.2. It is an order of magnitude for a typical data centre, not your provider's real figure; the
report opens with **"Estimated, not measured"** and lists every input. EcoLogits publishes no uncertainty
range, so none is shown.

**On Docker Desktop (macOS, Windows), `same_machine` only works for a server in a container** next to
the worker: the worker runs in a Linux VM and can't see a model served on the computer itself (e.g. via
`host.docker.internal`). Use `remote` for that. `deploy/docker-compose.ollama.yml` adds an Ollama
container on the AISC network:

```bash
cd <aisc>
./run.sh -f /path/to/aisc-plugin-energy/deploy/docker-compose.ollama.yml up -d ollama
./run.sh -f /path/to/aisc-plugin-energy/deploy/docker-compose.ollama.yml exec ollama ollama pull llama3.2:1b
```

Then add an LLM component with URL `http://ollama:11434/v1` and a placeholder secret (Ollama ignores it).

**Measured runs** read the machine's CPU use and power for *Idle Baseline* seconds (default 10) before
sending any request. The result is unreliable when the idle machine is already busier than the contention
threshold. Energy is reported above that idle draw, and gross (idle included) in the *Gross Energy*
measures. CodeCarbon's energy covers the machine's CPU package and RAM, not one process, so run it when
nothing else is.

**Results**: Energy and Emissions per Token (J, µg CO2eq), Energy Consumed, CO2 Emissions, Mean and P95
Latency per request (s), Throughput (tokens/s), Requests, Output and Input Tokens, Carbon Intensity; for
measured runs also Gross Energy Consumed, Gross Energy per Token, Average Power, Idle Baseline Power,
Background CPU Load and Reliable Measurements.
The report files are the same three as for ONNX models.

## Choosing the settings

Each evaluation has a config form. Every field has a description in the form; this section explains how
to pick the values. The *Settings used* section of `results_interpretation.md` shows the values each
run used.

### Start from a recipe

| Goal | Batch size | Minimum time | Compare with INT8 | Contention threshold |
|---|---|---|---|---|
| Quick check that it works | 0 | 5 s (default) | on | 10% |
| Numbers you will report (thesis, paper, audit) | how the model is used (see below) | 30-60 s | on | 10%; nothing else running |
| Footprint of a real-time service | 1 | 30 s | on | 10% |
| Footprint of batch scoring | your job's batch size, e.g. 256 | 30 s | on | 10% |
| Local run on a desktop (`run_local.py`) | any | any | any | 20-30% |

For numbers you will report, run each configuration at least three times and check that the results
agree. The *Reliable Measurements* card should be at 100% every time.

### What each field does

| Field | Default | How to choose |
|---|---|---|
| **Target Column** | none | The column with the true labels or values. Set it to get model quality and the INT8 quality check. Leave it empty only if the dataset has no labels. Load the config from the dataset to get a dropdown. |
| **Task Type** | auto | Decides the quality metric (accuracy or R²). *auto* treats text and integer targets, and decimal targets with at most 20 distinct whole values, as classification. Set *regression* for an integer regression target, e.g. a price in whole euros. |
| **Compare with INT8** | on | Measures a dynamically quantized copy next to the original. Turn it off to halve the run time when you only need the original model's footprint. |
| **Warm-up Passes** | 3 | Passes before measuring starts, so one-off setup isn't counted. 3 is enough for most models; 5-10 for large ones. |
| **Measured Passes** | 10 | Minimum number of measured passes. Usually the minimum time decides how many passes run, so only raise this for slow models where one pass takes more than a second. |
| **Minimum Measurement Time** | 5 s | The most important setting for accuracy. Energy is sampled every 0.5 s, so 5 s gives about 10 samples per variant. Use 30-60 s for numbers you will report. The run takes about this long per variant, twice with INT8. |
| **Batch Size** | 0 (whole dataset) | Rows per model call. Energy per inference depends strongly on it: per-call overhead is spread over more rows in larger batches. Match how the model will be used. 0 is the most efficient case and the easiest to compare, but it flatters a model that will serve single requests. |
| **Contention Threshold** | 10% | Above this background CPU load, results are marked unreliable. Keep 10% in AISC. Raise it to 20-30% only for local runs on a desktop, where idle apps often use 10-25% of the CPU. |
| **Idle Baseline** | 10 s | How long the machine's power is read before measuring, with nothing running. Energy figures are above this idle draw; the *Gross Energy* figures include it. See [Gross and above-idle energy](#gross-and-above-idle-energy). |
| **Country** | project setting, else LUX | Where the model will run. Sets the yearly average carbon intensity. Ignored when a carbon intensity is set. |
| **Carbon Intensity Override** | none | Your grid's g CO2eq/kWh, if you know it better than the country average, e.g. from [Electricity Maps](https://app.electricitymaps.com). See [Getting accurate carbon numbers](#getting-accurate-carbon-numbers). |
| **Send to Monitoring** | on | Sends the results to the project's monitoring endpoint, if one is set. See [Connect a monitoring system](#connect-a-monitoring-system). |
| **Model Name / Dataset Name** | fingerprints | How the model and dataset are named in the monitoring system. AISC doesn't pass the plugin their names, so leave them empty only if a short fingerprint (`onnx:3f9a2c1b`, `table-500x13:91c0e4aa`) is enough to recognise them. |

Country, carbon intensity, PUE and CPU power can also be set once for the whole project in the project
settings. Values in the evaluation form override them.

## Connect a monitoring system

The plugin can send each evaluation's results to an external monitoring system, for example an
OpenTelemetry Collector webhook that gathers results from many tools. Only the AISC plugin sends; the CLI
doesn't.

**Set it up once per project** (Settings → Configuration data), then select both on the plugin's config
page:

| Project setting | Kind | Example |
|---|---|---|
| `monitoring_endpoint_url` | Variable (String) | `http://10.100.52.117:8088/v1/sandbox-results` |
| `monitoring_api_key` | Secret | the key the monitoring team gave you, sent as `X-Api-Key` |

With *Send to Monitoring* on (the default), every evaluation then sends **one event per variant** (fp32,
int8), linked by a run ID the plugin creates. Each event is one JSON POST:

```json
{"run_id": "6c1f…", "source": "energy-footprint", "source_version": "0.1.0",
 "model": "credit-mlp-v2", "dataset": "credit-test", "variant": "int8",
 "started_at": "2026-11-22T10:00:00.000Z", "ended_at": "2026-11-22T10:00:12.400Z",
 "measurement_mode": "estimated-tdp", "intensity_source": "country-average", "reliable": true,
 "unit": "inference",
 "metrics": {"energy_uj_per_inference": 6.6, "emissions_ng_per_inference": 0.19,
             "mean_latency_ms": 0.30, "throughput": 6700000, "accuracy": 0.9365,
             "energy_savings_vs_fp32_pct": 14.2, "...": "..."}}
```

- `run_id`, `model`, `dataset`, `started_at`, `ended_at` and `metrics` are the common sandbox-results
  fields. The other fields tell the reader how to interpret the numbers: which variant, per what unit,
  measured or estimated, which carbon intensity source, and whether other work skewed the run.
- `metrics` has the figures under their `energy_summary.csv` names, every quality metric under a plain key
  (`Accuracy` → `accuracy`, `R²` → `r2`), and the INT8 saving on the INT8 event.
- `started_at` / `ended_at` are each variant's own measured window (UTC), so a reader can match the event
  with other energy readings of the same time.

The LLM plugin sends **one event per run**, with `unit` `token` (or `request`) and metric keys named after
the unit, plus how an estimate was made:

```json
{"run_id": "…", "model": "llama3.2:3b", "dataset": "builtin-prompts-20:5d0c1e2a", "variant": "llama3.2:3b",
 "measurement_mode": "estimated-per-token", "unit": "token",
 "estimate_basis": {"method": "ecologits", "model_size_b_params": 3.0, "gpus": 1, "pue": 1.2, "...": "..."},
 "metrics": {"energy_j_per_token": 0.18, "emissions_ug_per_token": 5.3, "mean_latency_s": 2.1,
             "tokens_per_s": 95, "requests": 20, "input_tokens": 312, "output_tokens": 4000, "...": "..."}}
```

**What you see.** The report gets one line under "How the numbers were obtained", e.g. "Monitoring
export: sent 2 events … Run ID …", and the evaluation gets a `monitoring_export.json` artifact with the
events and each one's status.

**When sending fails** (wrong key, endpoint down, no network from the eval worker), the evaluation still
succeeds with all its results. The report and the artifact say what failed. A 5xx answer, a timeout or a
connection error is retried once; a 4xx answer is not.

**Security.** The key is a project Secret: it is only sent in the `X-Api-Key` header, and never appears in
logs, reports or artifacts. Use an `https://` URL when the monitoring system offers one; on plain HTTP the
key travels unencrypted.

## Combining with other plugins

The plugin reports one quality number (accuracy or R²). That's enough to judge the INT8 trade-off,
because only this plugin sees the INT8 copy. For the **full model metrics** (precision, recall, F1, MCC,
calibration, …), also run the **Classification / Regression Performance** plugin on the same model and
dataset.

Run it in a **separate evaluation**, and preferably when **no other evaluation is running**. Energy
and latency are very sensitive to anything else using the CPU. Other plugins in the same evaluation run
in parallel, and so do evaluations started at the same time. In one test, another evaluation running
alongside turned a 14% INT8 energy saving into a −163% "loss".

The plugin measures this as **Background CPU Load**. When it exceeds the *Contention Threshold*
(default 10%) of the machine's CPU, the results page shows it in three places:

- the **Reliable Measurements** card drops below 100% and turns amber or red;
- the **Background CPU Load (%) - check first** chart, the first chart on the page, shows the load per
  variant;
- the **Error** column of the results table is ticked for each affected energy, emissions, latency
  and throughput value, with the load that caused it. Affected values no longer appear as KPI cards
  (AISC hides cards with errors), so an unreliable *Energy Savings vs FP32* is not shown as a headline.

Results also carry the dimension `contention = true`, and a warning is logged. Model quality and
carbon intensity don't depend on CPU load and are never marked.

Inside AISC the plugin only sees the eval container's VM, so background load is normally low. When you
run `scripts/run_local.py` natively on a desktop, idle desktop apps often use 10-25% of the CPU. In that
case raise the threshold (`--contention-threshold 30`), or close busy apps.

## Getting accurate carbon numbers

Emissions = energy × the carbon intensity of your electricity. The plugin uses the first source available:

1. **Your value** (`intensity_source = user`). Look up your region on
   [Electricity Maps](https://app.electricitymaps.com) (or ENTSO-E / EEA for the EU) and set the project
   setting `energy_carbon_intensity_g_per_kwh`, or the field in the evaluation form.
2. **Live data** (`electricity-maps-live`). Set the secret `electricity_maps_api_token` and the variable
   `electricity_maps_zone` (e.g. `LU`, `GR`, `DE`). This needs internet access from the sandbox; if the
   lookup fails, the plugin falls back to option 3.
3. **Country average** (`country-average`). CodeCarbon's yearly average for `energy_country_iso_code`
   (default `LUX`). Works offline.

**Live values inside AISC.** The eval worker container can reach the internet in the local stack:
a request from it to Electricity Maps gets an answer (401 without a token). Plugins run inside that
container, so live values work once the project has the `electricity_maps_api_token` **Secret** and
the `electricity_maps_zone` **Variable** selected on the plugin's config page. Check the
`intensity_source` dimension or `results_interpretation.md`: it says `electricity-maps-live` when it
worked. If the lookup fails, for example with a wrong token, no internet, or an unknown zone, the plugin
logs a warning and falls back to the country average. Deployments that block outgoing traffic need
the user value or the country average instead.

Other project settings: `energy_region`, `energy_pue` (data-centre overhead, default 1.0) and
`energy_cpu_power_watts` (see below). All are optional.

## Measured vs estimated energy

The plugin runs inside AISC's Linux eval container, so what it can measure depends on the host:

| Host | Result (`measurement_mode`) | To improve it |
|---|---|---|
| Linux, Intel/AMD CPU | `estimated-tdp` by default; `measured-rapl` with the override | Add `deploy/docker-compose.energy.yml` (see below) |
| Linux + NVIDIA GPU | GPU energy measured too | NVIDIA Container Toolkit, then add `deploy/docker-compose.energy-gpu.yml` |
| macOS / Windows (Docker Desktop) | `estimated-tdp`: CPU load × rated CPU power | Set `energy_cpu_power_watts` to your chip's real wattage (gives `estimated-user-power`) |

Estimates still compare variants fairly, because both are estimated the same way. Treat the absolute kWh
figures as approximate.

Even `measured-rapl` covers only the CPU package: CodeCarbon 3.3.1 reads RAPL without the DRAM domain and
always models RAM from its size. Disk, network, fans and power-supply losses are not counted.

### Gross and above-idle energy

Both plugins measure with CodeCarbon in *machine* mode: the CPU package (RAPL counters, or TDP × the
machine's load) plus RAM. Before measuring they read the idle machine for *Idle Baseline* seconds. Every
figure is then reported two ways:

- **above idle** (*Energy Consumed*, *Energy per Inference*/*Token*, *CO2 Emissions*, *CPU/RAM/GPU Energy*,
  *Energy Savings vs FP32*): gross minus idle power over the same time, per component, never below 0. This
  is the figure to compare models with.
- **gross** (*Gross Energy Consumed*, *Gross Energy per Inference*/*Token*, *Average Power*): what CodeCarbon
  read, idle draw included.

So the boundary is the same with and without RAPL, and the savings no longer depend on the host. RAM above
idle is usually about 0, because CodeCarbon models it as constant.

> **Contract change (R10).** Measure names, units and dimensions that existed stay, but energy and
> emissions values are now above idle, and ONNX runs moved from *process* to *machine* mode (the *Tracking
> Mode* setting is gone). Added: the measures *Gross Energy Consumed*, *Gross Energy per Inference* /
> *per Token* / *per Request* and, for ONNX, *Idle Baseline Power*; the CSV/JSON keys `gross_energy_kwh`,
> `gross_emissions_kg`, `gross_energy_uj_per_inference` and (ONNX) `idle_power_w`; the event metrics
> `gross_energy_kwh`, `gross_energy_uj_per_inference` (or `gross_energy_j_per_<unit>`) and `idle_power_w`.
> Events now carry each variant's own `started_at` / `ended_at`.

When the idle reading is as high as the run's own (usually other work ran while idle was read, or the run
was very short), the energy above idle can't be told apart from noise. That variant is then marked
unreliable (`contention = true`, `reliable: false`), and the report says why. Re-run with nothing else
running, a longer *Idle Baseline* and a longer *Minimum Measurement Time*.

### Turning on hardware measurement (Linux hosts)

Add the override files after AISC's own compose files:

```bash
docker compose ... -f /path/to/aisc-plugin-energy/deploy/docker-compose.energy.yml up      # CPU (RAPL)
docker compose ... -f /path/to/aisc-plugin-energy/deploy/docker-compose.energy-gpu.yml up  # + NVIDIA GPU
```

Then check what the plugin will see:

```bash
docker compose ... exec aisc-eval-worker python /app/plugins/aisc-plugin-energy/scripts/check_power_meters.py
```

> **Security trade-off.** Docker hides the CPU energy counters from containers on purpose: they can leak
> secrets through a side channel ([Platypus, GHSA-jq35-85cj-fj4p](https://github.com/moby/moby/security/advisories/GHSA-jq35-85cj-fj4p)).
> A plain volume mount can't undo that. `docker-compose.energy.yml` uses `security_opt: systempaths=unconfined`,
> which also un-hides Docker's other masked paths for the eval worker, and every plugin the worker runs gets
> that access. Use it only on hosts dedicated to evaluation, with plugins you trust.

### Apple Silicon: x86 emulation

AISC pins `aisc-eval-worker` to `platform: linux/amd64`. On an Apple Silicon Mac the worker therefore runs
under x86 emulation: inference is slower and the energy figures don't represent native performance.
`check_power_meters.py` warns about this (it reports the CPU as `VirtualApple`). For thesis-quality
numbers, measure on a native Linux host.

## Troubleshooting

**An evaluation shows "Attention needed", or the task is FAILURE in Flower.** AISC saves a failed
plugin's error, but the webapp doesn't display it yet, and `plugin_execution.log` isn't attached when a
plugin fails. To read the latest errors, run this from the AISC repo:

```bash
docker exec -w /app aisc-backend python manage.py shell -c '
from aisc_backend.models import EvaluationPlugin
for ep in EvaluationPlugin.objects.exclude(error_message="").order_by("-id")[:5]:
    print(ep.plugin_config.plugin.display_name, ep.evaluation.pid)
    print("  ", ep.error_message.strip().splitlines()[-1])'
```

When one plugin in an evaluation fails, AISC cancels the others (they show as REVOKED). Run this plugin
in its own evaluation.

**"The model and dataset don't match".** The model expects different input columns from the ones in the
dataset. Upload the dataset the model was trained on, and set the target column so it is not fed to the
model. With the sample data, pair `classification_mlp.onnx` with `classification_test.csv`, or
`regression_mlp.onnx` with `regression_test.csv`.

**"The size of '…' can't be read from its name"** (LLM plugin, remote). Set *Model Size (billion
parameters)* in the evaluation settings, or *Energy per 1000 Output Tokens* if your provider publishes a
figure.

**"The reply … has no token counts"** (LLM plugin). The endpoint doesn't return `usage` in its replies, so
tokens can't be counted. OpenAI, vLLM, Ollama and llama.cpp do; check the URL points at the
OpenAI-compatible API (usually ending in `/v1`).

## Development

```bash
uv sync --dev
uv run pytest            # tests generate their own sample models
uv run ruff check . && uv run ruff format --check .
```

The LLM plugin's tests run against a local fake endpoint, which you can also start by hand to try the
plugin without a model: `uv run python scripts/fake_openai_server.py --port 8099` (then use
`http://127.0.0.1:8099/v1`). The AISC contract has two baselines, `tests/contract/baseline.json` (ONNX)
and `tests/contract/llm_baseline.json`; `scripts/contract_snapshot.py --check` compares both.

Keep heavy imports (numpy, pandas, onnxruntime, codecarbon, requests) **inside functions**. The AISC
backend imports the plugin to build its forms without installing these dependencies.
