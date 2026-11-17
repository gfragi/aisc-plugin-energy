# Plan: send AISC results to an external monitoring endpoint

Extends the framework (`docs/sdlc/intent.md`, `spec.md`; steps 1–4 done, step 5 drafted). This is a new
requirement, so the spec gains it as **R8** (and LLM evaluation as **R9**, planned separately next).
Status: approved, 2026-11-17.

## Context

The partner's monitoring system collects AI-sandbox results from many tools. It exposes an
OpenTelemetry Collector webhook receiver (`POST …/v1/sandbox-results`, header `X-Api-Key`, JSON body)
and stores each POST as a log record whose body fields become attributes (`metrics.r2` →
`LogAttributes["metrics.r2"]`). Example body:

```json
{"run_id": "abc123", "model": "xgb-v1", "dataset": "hr-test",
 "started_at": "2026-11-08T17:00:00Z", "ended_at": "2026-11-08T17:12:30Z",
 "metrics": {"r2": 0.87, "rmse": 0.063}}
```

Goal: every AISC evaluation of this plugin can send its results there, so energy, emissions, latency
and quality appear in the shared monitoring next to other tools' results.

Decisions (agreed):
- **Only the AISC plugin sends.** The CLI doesn't, for now. The payload building is generic and lives in
  core, so other front-ends can send later.
- **One event per variant** (fp32, int8, …), linked by a shared `run_id`.
- **Export comes first;** LLM evaluation (local measured, remote estimated per token) is the next step.

Findings that shape the design:
- AISC passes the plugin **no evaluation ID, model name or dataset name**: only file contents, the
  form config and project settings (`apps/eval/aisc_eval/plugin_runtime.py`,
  `celery_tasks.py`). So the plugin creates `run_id` itself (UUID) and identifies the model and dataset
  by an optional label from the form, else a short content fingerprint (`onnx:3f9a2c1b`).
- `MeasurementResult` has no start/end times yet; `measure()` records them now (UTC, ISO 8601).

## Design

**Payload, `core/export.py` (no AISC or ONNX imports; boundary test applies).**
`build_events(output, *, run_id, model, dataset, source="energy-footprint", version) -> list[dict]`,
one dict per variant:

```json
{"run_id": "…uuid…", "source": "energy-footprint", "source_version": "0.2.0",
 "model": "onnx:3f9a2c1b", "dataset": "csv:500x13:91c0e4aa", "variant": "int8",
 "started_at": "…Z", "ended_at": "…Z",
 "measurement_mode": "estimated-tdp", "intensity_source": "country-average", "reliable": true,
 "unit": "inference",
 "metrics": {"energy_uj_per_inference": 6.6, "emissions_ng_per_inference": 0.19,
             "mean_latency_ms": 0.30, "p95_latency_ms": 0.51, "throughput": 6.7e6,
             "average_power_w": 44.4, "background_cpu_pct": 14.3,
             "carbon_intensity_g_per_kwh": 105.3, "accuracy": 0.9365,
             "energy_savings_vs_fp32_pct": -107.2}}
```

- Same top-level names as the partner's example (`run_id`, `model`, `dataset`, `started_at`, `ended_at`,
  `metrics`), plus fields the monitoring needs to read the numbers honestly: `variant`, `unit`,
  `measurement_mode`, `intensity_source`, `reliable`.
- Metric keys are the report's own keys (`energy_uj_per_inference`, … as in `energy_summary.csv`).
  Quality metrics use a snake-case slug of their name (`Accuracy` → `accuracy`, `R²` → `r2`).
  `energy_savings_vs_fp32_pct` is present on non-FP32 variants.
- Plain numbers and strings only, so the collector's flattening gives clean attributes
  (`metrics.energy_uj_per_inference`).

`send_events(events, url, api_key, *, timeout=10) -> ExportResult`:
- one POST per event, header `X-Api-Key`, JSON body, with `requests` imported inside the function;
- one retry on connection errors and 5xx responses;
- never raises. It returns sent/failed counts and the first error. **The API key is never logged or
  written to a file.**

**AISC front-end.**
- Project settings, set once per project, both optional:
  - `monitoring_endpoint_url` (Variable, String), e.g. `http://10.100.52.117:8088/v1/sandbox-results`;
  - `monitoring_api_key` (Secret).

  Labels say "optional", as for the other settings.
- Evaluation form, a new group:
  - **Send to monitoring** (on by default; only acts when the endpoint is set);
  - **Model name** and **Dataset name** (optional labels, default: the content fingerprints).
- After the reports are uploaded, `evaluate()` builds and sends the events.
- The outcome is visible to the user:
  - a log line ("Sent 2 of 2 events to the monitoring endpoint" or the error);
  - an artifact `monitoring_export.json` with the events as sent and the result per event (no key);
  - one line in `results_interpretation.md`'s "How the numbers were obtained".

  None of these appear when no endpoint is configured, so the AISC contract (the baseline scenarios
  have no endpoint) stays unchanged.
- A failed send never fails the evaluation: the energy results are already stored.

**Times.** `measure()` records `started_at`/`ended_at` around the measured window. They're added to
`MeasurementResult` as last fields and kept out of `summary()`, so the CSV and JSON keys don't change.
The event's `started_at`/`ended_at` cover the whole run: first variant's start to last variant's end.

## Files that change

| File | Change |
|---|---|
| `core/export.py` | new: `build_events`, `send_events`, `ExportResult`, `slug()` |
| `core/measure.py`, `core/result.py` | `started_at`/`ended_at` recorded; kept out of `summary()` |
| `core/report.py` | one line about the export, only when there was one |
| `frontends/aisc_plugin.py`, `frontends/aisc_form.py` | the two project settings; the form group; send after the reports; artifact |
| `pyproject.toml` | version 0.1.0 → 0.2.0 (AISC caches plugins by version; the form changes) |
| `tests/test_export.py` | new: payload shape, local HTTP test server, failures |
| `README.md`, `docs/ARCHITECTURE.md`, `docs/sdlc/spec.md` | how to connect monitoring; code map; R8/R9 |

## Order of work

One commit each. Tests, ruff, contract check and the golden reports/measures pass after every commit.
The user commits; I suggest messages as subject plus body.

1. **Times and payload.** `started_at`/`ended_at` in `measure()`; `core/export.py` `build_events`
   with tests (keys, one event per variant, slugs, savings only on non-FP32, plain JSON types).
2. **Sending.** `send_events` with tests against a local `http.server` in a thread:
   - the header and body arrive as sent;
   - a 500 then 200 is retried;
   - 4xx isn't retried;
   - an unreachable port and a timeout return failures without raising;
   - the key appears in no log record.
3. **AISC front-end.** Settings, form group, sending after the reports, artifact, report line, version
   bump. Tests:
   - with the endpoint set, a plugin run posts N variant events to the local server;
   - without it, nothing is sent and the outputs are byte-identical (contract plus goldens).
4. **Docs and spec.** README "Connect a monitoring system", ARCHITECTURE, spec R8 (export) and R9 (LLM,
   next step).

## Risks

| Risk | Mitigation |
|---|---|
| The API key leaks | Read only via `get_secret`. Never in logs, artifacts or reports. A test asserts it appears in no log record and not in `monitoring_export.json` |
| The endpoint is down or slow and blocks the evaluation | 10 s timeout, one retry, never raises. The evaluation finishes with its results; the failure is logged and in the artifact |
| The eval worker can't reach the endpoint's network | Checked by hand with your approval (see Proof). The failure message names the URL and the error |
| The monitoring side expects other field names | The payload keeps the example's top-level names. Agree the extra fields with the partner before the first real send; changing names later is one function |
| Plain HTTP and a shared key in transit | Use the URL the partner gives (https when available). Documented; nothing secret is in the body |
| Contract changes | Export outputs appear only when an endpoint is set; the contract scenarios have none. The version bump is the only visible change, and it is needed so AISC reloads the plugin |

## Proof

- **R8:** `tests/test_export.py` checks:
  - with a local test server as the endpoint, a plugin run sends one event per variant with the shared
    `run_id`, the right header, and the expected keys;
  - a failing server leaves the evaluation successful, with the failure in the artifact.
- **R2:** the contract test, the 18 golden reports and the 214 golden measures are unchanged when no
  endpoint is set.
- **By hand, only with your go-ahead**, because it sends data to the partner's system:
  1. In the local AISC, set the endpoint URL and key in the project, run one evaluation, and check the
     events arrive (the partner's log view shows them as in your example).
  2. Before that, one `curl` from inside `aisc-eval-worker` checks the worker can reach
     `10.100.52.117:8088`.
- `uv run pytest`, `uv run ruff check . && uv run ruff format --check .` pass.
