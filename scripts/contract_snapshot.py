"""Snapshot of the plugin's public contract with AISC, to check that a refactor changes nothing visible.

Records, per scenario, the structure of the results but not their values:
- every measure's name, unit, direction and dimension keys;
- the artifact file names;
- the energy_summary.csv header and the energy_report.json keys;
- the section headings of results_interpretation.md.

The LLM plugin's contract is kept in its own file, tests/contract/llm_baseline.json, run against a local fake
OpenAI-compatible endpoint, so the Inference Energy plugin's baseline never changes because of it.

Usage:
    uv run python scripts/contract_snapshot.py --write   # (re)write both baselines
    uv run python scripts/contract_snapshot.py --check   # compare with the baselines, exit 1 on a difference
"""

import argparse
import csv
import io
import json
import sys
import warnings
from pathlib import Path

from fake_openai_server import FakeOpenAIServer
from make_sample_data import make_classification_sample, make_regression_sample

from aisc_plugin_energy import InferenceEnergyPlugin, LlmEnergyPlugin

BASELINE = Path(__file__).resolve().parent.parent / "tests" / "contract" / "baseline.json"
LLM_BASELINE = BASELINE.with_name("llm_baseline.json")
# Short runs; threshold 100% so background load never flags a run and the report's shape is stable
FAST = {
    "warmup_runs": 1,
    "repetitions": 3,
    "min_duration_seconds": 0.2,
    "contention_threshold_pct": 100,
    "idle_baseline_seconds": 2,
}
SCENARIOS = {
    "classification_int8": ("classification", {"target_feature": "target", "compare_int8": True}),
    "regression_fp32": ("regression", {"target_feature": "target", "compare_int8": False}),
    # Without a target, the dataset must not contain the target column
    "classification_no_target": ("classification_features_only", {"compare_int8": True}),
}


# Short LLM runs against the fake endpoint; threshold 100% so the idle machine never flags a run
LLM_FAST = {"warmup_requests": 1, "repetitions": 1, "min_duration_seconds": 0.2, "contention_threshold_pct": 100}
LLM_SCENARIOS = {
    "remote_estimate_token": {"location": "remote"},
    "remote_estimate_request": {"location": "remote", "functional_unit": "request"},
    "remote_user_figure": {"location": "remote", "wh_per_1000_tokens": 0.5},
    "same_machine_measured": {"location": "same_machine", "idle_baseline_seconds": 2},
}
LLM_MODEL = "llama3.2:3b"


def _samples() -> dict[str, tuple[bytes, bytes]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the sample MLPs stop before convergence on purpose
        samples = {
            "classification": make_classification_sample(rows=500),
            "regression": make_regression_sample(rows=500),
        }
    encoded = {kind: (model, df.to_csv(index=False).encode()) for kind, (model, df) in samples.items()}
    model, df = samples["classification"]
    encoded["classification_features_only"] = (model, df.drop(columns=["target"]).to_csv(index=False).encode())
    return encoded


def scenario_contract(model: bytes, dataset: bytes, config: dict) -> dict:
    artifacts: dict[str, bytes] = {}
    plugin = InferenceEnergyPlugin()
    plugin._set_artifact_callback(lambda name, content: artifacts.update({name: content}))
    plugin.set_input_content("model", model)
    plugin.set_input_content("test-dataset", dataset)
    measures = plugin.export_metrics(plugin.evaluate({**FAST, **config}))
    return _contract(measures, artifacts)


def llm_scenario_contract(url: str, config: dict, prompts: bytes | None = None) -> dict:
    artifacts: dict[str, bytes] = {}
    plugin = LlmEnergyPlugin()
    plugin._set_artifact_callback(lambda name, content: artifacts.update({name: content}))
    plugin.set_input_content("llm", json.dumps({"endpoint_url": url, "secret_key": "", "model": LLM_MODEL}).encode())
    if prompts is not None:
        plugin.set_input_content("prompts", prompts)
    measures = plugin.export_metrics(plugin.evaluate({**LLM_FAST, **config}))
    return _contract(measures, artifacts)


def _contract(measures: list, artifacts: dict[str, bytes]) -> dict:
    report = json.loads(artifacts["energy_report.json"])
    interpretation = artifacts["results_interpretation.md"].decode()
    return {
        "measures": _sorted_dicts(
            [
                {
                    "name": m.name,
                    "variant": (m.dimensions or {}).get("variant"),
                    "unit": m.unit,
                    "direction": m.direction.value if m.direction else None,
                    "dimensions": sorted(m.dimensions or {}),
                }
                for m in measures
            ]
        ),
        "artifacts": sorted(artifacts),
        "csv_header": next(csv.reader(io.StringIO(artifacts["energy_summary.csv"].decode()))),
        "json_keys": sorted(report),
        "json_variant_keys": sorted({key for variant in report["variants"] for key in variant}),
        "json_hardware_keys": sorted({key for variant in report["variants"] for key in variant["hardware"]}),
        "interpretation_headings": [line for line in interpretation.splitlines() if line.startswith("#")],
    }


def snapshot() -> dict:
    samples = _samples()
    return {name: scenario_contract(*samples[kind], config) for name, (kind, config) in SCENARIOS.items()}


def llm_snapshot() -> dict:
    prompts = b"question\nWhat is 2 + 2?\nName a colour.\n"
    with FakeOpenAIServer() as server:
        current = {name: llm_scenario_contract(server.url, config) for name, config in LLM_SCENARIOS.items()}
        current["prompts_dataset"] = llm_scenario_contract(server.url, {"prompt_template": "Q: {{question}}"}, prompts)
    return current


def _sorted_dicts(items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda d: (d["name"], d["variant"] or ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="Write the baseline")
    group.add_argument("--check", action="store_true", help="Compare with the baseline")
    args = parser.parse_args()

    changed = False
    for path, current in ((BASELINE, snapshot()), (LLM_BASELINE, llm_snapshot())):
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n")
            print(f"Wrote {path}")
            continue
        baseline = json.loads(path.read_text())
        if current == baseline:
            print(f"Contract unchanged ({path.name}).")
            continue
        changed = True
        for name in sorted(set(baseline) | set(current)):
            for key in sorted(set(baseline.get(name, {})) | set(current.get(name, {}))):
                before, after = baseline.get(name, {}).get(key), current.get(name, {}).get(key)
                if before != after:
                    print(f"{path.name} {name}.{key}:\n  baseline: {before}\n  current:  {after}")
    if changed:
        sys.exit(1)


if __name__ == "__main__":
    main()
