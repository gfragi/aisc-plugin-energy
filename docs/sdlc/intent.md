# Intent: generalise the energy plugin into a measurement framework

Status: draft, 2026-10-30. Owner: George Fragiadakis.

## Problem

The package measures one kind of thing: a tabular ONNX model on the CPU, FP32 vs dynamic INT8, scored
by accuracy or R², inside AISC. The measurement method around it (warm-up, minimum duration, CodeCarbon
tracking, measured-vs-estimated labelling, carbon-intensity resolution, contention detection,
interpretation report) is the valuable part, but it is tied to ONNX and AISC. Pilots whose models are
not tabular ONNX cannot use it:

- models that cannot be exported to ONNX (e.g. TabPFN/TabICL, LLM calls);
- closed or sensitive models that cannot leave the owner's site (e.g. a proprietary biometric SDK
  with enrol / 1:1 verify / 1:N identify operations on personal data).

## Proposed outcome

One validated measurement method, reusable for any workload:

- the AISC plugin keeps working exactly as today for open ONNX models;
- any Python function can be measured, with energy and CO2 reported per **functional unit**
  (inference, enrolment, search, token);
- the comparison is between any **variants** (precision, batch size, gallery size, model A vs B), not
  only FP32 vs INT8;
- the quality metric is supplied by the user (accuracy, R², FNMR@FMR, rank-1, ...);
- a standalone runner lets a model owner measure on their own machine and share only the reports;
- run-to-run variance is measured and reported, not left to the user.

Added 2026-11-22, with the AISC front-end in the foreground:

- results reach the partner's monitoring system: the AISC plugin sends each evaluation to an external
  endpoint (an OpenTelemetry Collector webhook) next to other tools' results;
- LLMs can be evaluated in AISC: measured when served on the same machine, estimated per token (and
  labelled so) when remote.

## Affected users and systems

- AISC users and the UL/LIST platform team (plugin interface, report format, measure names).
- Pilot owners who will run the standalone runner.
- Existing outputs: `measures.json`, `energy_summary.csv`, `energy_report.json`,
  `results_interpretation.md`.

## Constraints

- No change to AISC-visible behaviour (measure names, units, dimensions, report files) unless stated.
- Heavy imports stay inside functions; the AISC backend imports the plugin without its dependencies.
- `energy_footprint.InferenceEnergyPlugin` stays importable from the package root.
- Python >= 3.12, uv. Small commits. About 6 hours a week of developer time.
- The repo is public: no partner-confidential details (SDK names, data, results).

## Open questions

- Package layout: subpackages in one distribution (proposed) or separate distributions later?
- Default number of trials in AISC: 1 (fast) or 3 (reliable)?
- Should the standalone runner's report be uploadable into AISC as an evaluation artefact?
- Naming: keep "inference" in metric names for AISC compatibility, or alias to "unit"?
