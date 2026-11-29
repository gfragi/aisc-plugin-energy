# Plan: LLM evaluation in AISC (R9)

Spec: R9 in `docs/sdlc/spec.md`, step 8. Status: approved, 2026-11-23.

## Context

R9: "An AISC LLM input is measured: an endpoint on the same machine with measured (whole-machine) energy,
a remote endpoint with latency, tokens and a per-token energy estimate labelled as such." Results also
go through the monitoring export (R8).

Agreed decisions:
- **Same machine → measured** (CodeCarbon in `machine` tracking mode). **Remote → estimated per token**,
  labelled as an estimate everywhere.
- **The user chooses which mode applies**, with a form field "Where the model runs" that defaults to
  *remote (estimate)*. A run is never labelled measured unless the user chose that.
- **Estimate:** our own implementation of EcoLogits' published LLM-inference energy model, with no new
  dependency. Form overrides: model size and "Wh per 1000 tokens".
- **Export:** events with unit `token` or `request`.

Findings that shape the design:
- **AISC already has an `llm` input type** (`InputType.LLM`, interface 0.3.0, already installed). Its
  JSON is `LLMConfig{endpoint_url, secret_key, model}`:
  - the endpoint is OpenAI-compatible;
  - `model` is picked per run from a dropdown that AISC fills from the endpoint's `/models`;
  - the worker injects the key as the project secret named by `secret_key`, which we read with
    `get_secret(llm.secret_key)`. The key is never typed by the user, logged or stored.
- **The AISC loader registers every plugin class a package exports** (`aisc_plugin_manager/loader.py`).
  So a second class next to `InferenceEnergyPlugin` appears as a second plugin and leaves the first one
  untouched.
- **AISC's own LLM plugins** (LLM Evaluation, LangBiTe) take a prompts dataset plus a free-text model
  name; LLM Evaluation's prompt template uses `{{column}}` placeholders. We reuse that format, so the
  same dataset works in both plugins.
- **What "same machine" can mean.** The eval worker is a Linux container; on Docker Desktop it runs in
  a VM. "Same machine" can only mean a server on the same Docker host, e.g. an `ollama` container next
  to the worker. An LLM running on the Mac itself (`host.docker.internal`) can't be measured from inside
  the container. The form help and the docs say so.
- **The contention check needs a different reference here.** In machine mode the LLM server is another
  process, so today's "machine minus own process" check would count the server's own work as
  background load. Measured mode therefore takes a short **idle baseline** before measuring (machine
  CPU and power with no requests). Contention is judged on that baseline.

## Design

**New plugin `LlmEnergyPlugin`** ("LLM Energy & Carbon Footprint"), exported from the package root
next to `InferenceEnergyPlugin`.

Inputs:
- `llm`: `InputType.LLM`, required, read with the default JSON provider;
- `prompts`: an optional DATASET (CSV or Parquet). Without it, a built-in set of about 20 short, public,
  generic prompts is used.

Form (`frontends/aisc_llm_form.py`):

| Field | Default | Notes |
|---|---|---|
| `location` | `remote` | `remote` (estimate per token) or `same_machine` (measure the whole machine); help explains the Docker Desktop case |
| `prompt_template` | `{{prompt}}` | `{{column}}` placeholders, same format as LLM Evaluation |
| `max_tokens`, `temperature` | 256, 0.0 | sent with every request |
| `functional_unit` | `token` | `token` (output tokens) or `request` |
| `warmup_requests` | 2 | not measured |
| `repetitions` | 1 | passes over the prompts |
| `min_duration_seconds` | 30 | measured mode only |
| `idle_baseline_seconds` | 10 | measured mode only; 2-300 s. It can't be turned off: without it the LLM server's own work would count as background load |
| `contention_threshold_pct` | 10 | measured mode: idle machine CPU above this marks the run unreliable |
| `model_size_b_params` | none | used by the estimate; guessed from the model name (`llama3.2:3b` gives 3), and the report says when it was guessed |
| `wh_per_1000_tokens` | none | estimate override: when set, the formula isn't used |
| `request_timeout_seconds` | 120 | per request |
| `country_iso_code`, `carbon_intensity_g_per_kwh` | none | as in the ONNX plugin |
| `send_to_monitoring`, `dataset_name` | true, none | `model` in events = the selected model name |

Project settings: the same keys as the ONNX plugin, so a project sets them once (country, intensity,
PUE, CPU power, Electricity Maps, monitoring). `_checked_settings` / `_number_setting` move to a small
shared mixin, with no behaviour change.

**Adapter `adapters/openai_chat.py`** (requests imported inside functions; boundary test applies):
- `ChatEndpoint(url, api_key, model, timeout)`: POST `{url}/chat/completions`, non-streaming.
- `ChatWorkload`:
  - `batches()` = the rendered prompts;
  - `run(prompt)` returns `usage.completion_tokens` (unit `token`) or 1 (unit `request`);
  - it keeps input and output token totals and the responses' `model` field;
  - a response without `usage` fails with a clear message.
- `ChatVariant(name=model, ...)`. One variant per run.

**Core (generic, no LLM or AISC names):**
- `core/estimate.py`:
  - `estimate(workload, *, variant, energy_per_unit, intensity_g_per_kwh, ...)` runs timed passes with
    no tracker and returns a `MeasurementResult` with `measurement_mode="estimated-per-token"` (or
    `-per-request`);
  - `llm_energy_wh(active_params_b, output_tokens, latency_s)` implements EcoLogits' method
    (https://ecologits.ai/latest/methodology/llm_inference/, read 2026-11-23): GPU energy per output
    token, GPU count from model memory (16-bit weights, H100 80 GB), server energy over the request
    latency (bounded by EcoLogits' latency model), times PUE. EcoLogits publishes no uncertainty
    range, so none is invented: the report gives the central value and every input.
- `core/measure.py`:
  - the timed-pass loop is factored out so `estimate()` reuses it, with identical behaviour;
  - `measure(..., background_from=idle_baseline)` is an optional parameter: when given, contention
    comes from the idle baseline instead of machine minus process. The default is unchanged.
  - `idle_baseline(settings, seconds)` returns idle machine CPU % and power W.
- `core/carbon.py`: `country_average_g_per_kwh(country, region)` reads CodeCarbon's bundled data, so
  an estimate gets emissions without a tracker.
- `core/measures.py`:
  - a second metric table, `PER_UNIT_METRICS` (named after the unit, not the LLM, so core stays generic),
    holds the new plugin's contract. `METRICS` and its rows don't change.
  - Its measures: Energy Consumed (Wh), Energy per Token or Energy per Request (J), CO2 Emissions
    (mg CO2eq), Emissions per Token or Emissions per Request (µg CO2eq; at about 0.01 mg per token, mg would
    round to 0.000 in the AISC table), Mean and P95 Latency (s), Throughput (tokens/s or requests/s),
    Requests, Output Tokens, Input Tokens, Carbon Intensity.
  - Measured mode only: Average Power (W), Idle Baseline Power (W), Background CPU Load and Reliable
    Measurements.
  - Dimensions: `variant` (the model), `measurement_mode`, `intensity_source`, `contention`.
  - Adapter counts (requests, tokens, served model names) travel in a new `VariantOutput.details`.
- `core/report.py`: the interpretation report gets an LLM section:
  - estimated runs open with "Estimated, not measured", then the formula, model size (and whether it
    was guessed) and the other inputs;
  - measured runs show the idle baseline and that whole-machine energy includes the server's idle draw.
- `core/export.py`: for unit `token`/`request`, metric keys follow the unit (`energy_j_per_token`,
  `emissions_ug_per_token`, `tokens_per_s`, `mean_latency_s`, …), and the event gains an
  `estimate_basis` field. ONNX events stay byte-identical, enforced by an existing test.

## Files that change

| File | Change |
|---|---|
| `core/estimate.py` | new: `estimate()`, `llm_energy_wh()` |
| `core/measure.py` | timed-pass loop factored out; `idle_baseline()`; optional `background_from` |
| `core/carbon.py` | `country_average_g_per_kwh()` |
| `core/measures.py`, `core/report.py`, `core/export.py` | LLM metric table, LLM report section, unit-aware event keys |
| `adapters/openai_chat.py` | new: endpoint, workload, variant, built-in prompts |
| `frontends/aisc_llm_plugin.py`, `frontends/aisc_llm_form.py` | new plugin and form |
| `frontends/aisc_settings.py` | new: shared settings mixin (moved from `aisc_plugin.py`, no behaviour change) |
| `frontends/aisc_plugin.py` | uses the mixin |
| `__init__.py` | exports `LlmEnergyPlugin` |
| `scripts/contract_snapshot.py`, `tests/contract/llm_baseline.json` | LLM scenarios in a **separate** baseline file; `baseline.json` untouched |
| `tests/` | `test_estimate.py`, `test_openai_chat.py` (fake OpenAI-compatible server in a thread), `test_llm_plugin.py`, LLM cases in `test_export.py` |
| `deploy/docker-compose.ollama.yml` | optional: an Ollama service on the AISC network for the measured mode |
| `README.md`, `docs/ARCHITECTURE.md`, `docs/sdlc/spec.md` | how to add an LLM component and evaluate it; code map; R9 status |

Version stays 0.1.0.

## Order of work

One commit each. After every commit, these pass and are reported: `uv run pytest`, `uv run ruff check .`,
`uv run ruff format --check .` and `scripts/contract_snapshot.py --check` against the unchanged
`baseline.json`. At the end of each I list the changed files and suggest
`git commit -m "<subject>" -m "<body>"`, without Co-Authored-By.

1. **Core.**
   - Factor out the pass loop.
   - Add `estimate()`, `llm_energy_wh()`, `idle_baseline()`, `background_from` and
     `country_average_g_per_kwh()`.
   - Tests: the formula against values computed by hand from EcoLogits' constants (the page has no
     worked example); estimate labelling; idle-baseline contention;
     `measure()` without the new arguments behaves as before.
2. **Adapter.** `openai_chat.py` plus built-in prompts. Tests against a local fake server:
   - template rendering and token counting;
   - the key is sent only in the `Authorization` header and appears in no log record;
   - a missing `usage` gives a clear error;
   - a timeout fails the request without hanging.
3. **Measures, report, export.**
   - `PER_UNIT_METRICS`, the report section and the unit-aware event keys.
   - Tests: ONNX rows and events are unchanged; LLM rows carry the estimate label.
4. **AISC plugin.**
   - Settings mixin, form, `LlmEnergyPlugin`, root export, monitoring export.
   - The LLM contract baseline, with scenarios `remote_estimate_token`, `remote_estimate_request` and
     `same_machine_measured`, run against the fake server.
5. **Docs and by-hand proof.** README, ARCHITECTURE, the spec's R9 status, and the optional Ollama
   compose file.

## Risks

| Risk | Mitigation |
|---|---|
| The estimate is read as a measurement | `measurement_mode=estimated-per-token` on every value; the report opens with "Estimated, not measured" and shows every input; `estimate_basis` in events |
| The model size is unknown for a remote model | Guessed from the name only when the name has an `Nb` part, and the report says so; otherwise the field is required (clear error) unless `wh_per_1000_tokens` is set |
| "Same machine" is chosen for an LLM the worker can't see (macOS host) | Form help and docs explain it. The idle baseline and the low process CPU are logged, so a reviewer can see that the server's load isn't there |
| Whole-machine energy includes idle draw and other containers | Idle baseline power is reported; contention is flagged from the idle CPU; documented |
| Changing `measure()` alters ONNX results | Defaults unchanged; the contract test, the 137 existing tests and the golden outputs pass after each commit |
| The API key leaks | Read only via `get_secret(llm.secret_key)`; tests check it is absent from logs, artifacts and `monitoring_export.json` |
| A project points two settings at the same secret | The LLM key is never sent to Electricity Maps or as the monitoring key: when they are equal, that service gets nothing and the report says why |
| AISC doesn't show the new class under the existing 0.1.0 | Restart the local stack (`./run.sh`) so the loader re-imports the package; checked by hand |
| A slow remote endpoint makes runs long | `max_tokens`, `repetitions=1` and the request timeout by default; progress is reported per request |

## Proof

- **R9, automated:**
  - with a fake OpenAI-compatible server, the remote scenario reports tokens, latency and a per-token
    energy labelled `estimated-per-token`;
  - the measured scenario reports CodeCarbon energy in machine mode with an idle baseline;
  - both produce the three report files and the LLM measures, matching `llm_baseline.json`.
- **R8 for LLM runs:** one event with unit `token` reaches the local test server.
- **R2:** `baseline.json` is unchanged and the contract check passes; ONNX events are byte-identical.
- **By hand in the local AISC** (`/Users/gfragi/Projects/aisc`, `./run.sh`):
  1. An Ollama container on the AISC Docker network with a small model is registered as an LLM
     component, and run in *same machine* mode. Expected: `estimated-tdp` measured energy on Docker
     Desktop, with the VirtualApple caveat.
  2. The same component in *remote* mode gives an estimate.
  3. Only with your go-ahead: a run with the partner endpoint set, to see the LLM event arrive.
- `uv run pytest`, `uv run ruff check .` and `uv run ruff format --check .` all pass.

## Out of scope (later)

Comparing two LLMs in one run (a second optional `llm` input), streaming and time-to-first-token,
quality scoring of answers (use the LLM Evaluation plugin), and GPU measurement of the LLM server.

## Results of the by-hand check (2026-11-23)

Local AISC on Docker Desktop (Apple Silicon; the eval worker runs under x86 emulation and reports a
*VirtualApple* CPU). `llama3.2:1b` was served by Ollama 0.40.16 (`deploy/docker-compose.ollama.yml`, CPU only,
arm64), with 20 built-in prompts, max 64 output tokens and 2 warm-up requests. Country GRC: the worker's
CodeCarbon 3.3.3 gives 315.09 g CO2eq/kWh.

| | Same machine (CodeCarbon; estimated from TDP here, not measured) | Remote (estimated) |
|---|---|---|
| `measurement_mode` | `estimated-tdp` (no hardware counters in the VM) | `estimated-per-token` |
| Energy per output token | 16.7 J | 0.29 J (EcoLogits: 1 H100, PUE 1.2; size 1B read from the name) |
| Emissions per output token | 1,460 µg CO2eq | 25.4 µg CO2eq |
| Requests / output tokens | 20 / 1,142 | 20 / 1,142 |
| Mean latency, throughput | 19.3 s, 3.0 tokens/s | 11.9 s, 4.8 tokens/s |
| Power | 49.4 W average, 13.9 W idle (28% of the energy); idle CPU 6%, reliable | — |
| Monitoring export | 1 event, HTTP 200 from the partner endpoint | 1 event, HTTP 200 |

The remote figure matches a hand calculation from EcoLogits' constants (0.177 J GPU + 0.113 J server per
token). The gap to the measured CPU figure (about 58x) is expected: the estimate assumes a batched data-centre
GPU, while the measurement is a laptop CPU serving one request at a time.

Found and fixed during the check: progress went back to 0% while reading the idle machine, and the report's
scale table used ONNX wording and units for per-token runs. Found in AISC: an LLM component needs a secret,
so a keyless server (Ollama) needs a placeholder secret (documented in the README).

