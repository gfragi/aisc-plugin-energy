"""LlmEnergyPlugin end to end against a local fake OpenAI-compatible endpoint (scripts/fake_openai_server.py)."""

import json
import logging

import pytest
from energy_footprint.adapters.openai_chat import DEFAULT_PROMPTS, ChatError
from fake_openai_server import FakeOpenAIServer

from aisc_plugin_energy import InferenceEnergyPlugin, LlmEnergyPlugin

LLM_KEY = "llm-key-not-real"
MONITORING_KEY = "monitoring-key-not-real"
FAST = {"warmup_requests": 1, "repetitions": 1}


@pytest.fixture
def llm_server():
    with FakeOpenAIServer(completion_tokens=20) as s:
        yield s


@pytest.fixture
def sink():
    """Stands in for the monitoring endpoint: records every POST and answers 200."""
    with FakeOpenAIServer() as s:
        yield s


def make_plugin(server, *, model="llama3.2:3b", secret_key="", settings=None, prompts=None):
    plugin = LlmEnergyPlugin()
    plugin.uploaded = {}
    plugin._set_artifact_callback(lambda name, content: plugin.uploaded.update({name: content}))
    plugin._set_project_settings(settings or {})
    plugin.set_input_content(
        "llm", json.dumps({"endpoint_url": server.url, "secret_key": secret_key, "model": model}).encode()
    )
    if prompts is not None:
        plugin.set_input_content("prompts", prompts)
    return plugin


def rows(plugin, output) -> dict:
    return {m.name: m for m in plugin.export_metrics(output)}


def test_metadata_and_shared_project_settings():
    plugin = LlmEnergyPlugin()
    assert plugin.display_name == "LLM Energy & Carbon Footprint"
    inputs = {d.name: d for d in plugin.input_definitions}
    assert inputs["llm"].input_type.value == "llm" and inputs["llm"].required
    assert inputs["prompts"].input_type.value == "dataset" and not inputs["prompts"].required
    # Same settings, same order, as the Inference Energy plugin, so a project sets them once
    onnx = [d.model_dump() for d in InferenceEnergyPlugin().project_config_definitions]
    assert [d.model_dump() for d in plugin.project_config_definitions] == onnx


def test_remote_run_is_estimated_per_token_and_says_so(llm_server):
    plugin = make_plugin(llm_server)
    output = plugin.evaluate(FAST)
    measures = rows(plugin, output)

    assert len(llm_server.received) == 1 + len(DEFAULT_PROMPTS)  # warm-up + one pass
    m = output.variants[0].measurement
    assert m.measurement_mode == "estimated-per-token"
    assert m.estimate_basis["model_size_b_params"] == 3.0
    assert "read from the model name" in m.estimate_basis["model_size_source"]
    assert output.variants[0].details["requests"] == 20 and output.variants[0].details["output_tokens"] == 400
    energy = measures["Energy per Token"]
    assert energy.dimensions["measurement_mode"] == "estimated-per-token"
    assert "(estimated, not measured)" in energy.description
    assert "Background CPU Load" not in measures and "Reliable Measurements" not in measures
    assert {m.name for m in plugin.export_metrics(output)} <= set(plugin.get_metrics())
    # Country average without a tracker (LUX by default)
    assert measures["Carbon Intensity"].score == pytest.approx(105.263, rel=1e-3)
    report = plugin.uploaded["results_interpretation.md"].decode()
    assert report.startswith("# What these results mean\n\n## Estimated, not measured")
    assert "## Reading the charts" in report


def test_a_user_figure_replaces_the_estimate_exactly(llm_server):
    plugin = make_plugin(llm_server, model="gpt-4o-mini")
    output = plugin.evaluate({**FAST, "wh_per_1000_tokens": 0.5, "carbon_intensity_g_per_kwh": 200})
    m = output.variants[0].measurement

    assert m.estimate_basis["method"] == "user-wh-per-1000-tokens"
    assert m.energy_kwh == pytest.approx(400 * 0.5 / 1000 / 1000)
    assert m.emissions_kg == pytest.approx(m.energy_kwh * 200 / 1000)


def test_per_request_unit_counts_requests_but_estimates_from_tokens(llm_server):
    plugin = make_plugin(llm_server)
    output = plugin.evaluate({**FAST, "functional_unit": "request", "wh_per_1000_tokens": 1.0})
    measures = rows(plugin, output)
    assert measures["Energy per Request"].score == pytest.approx(20 * 1.0 / 1000 * 3600)  # 20 tokens, Wh -> J
    assert measures["Throughput"].unit == "requests/s"


def test_an_unknown_size_asks_for_it(llm_server):
    with pytest.raises(ValueError, match="Set Model Size"):
        make_plugin(llm_server, model="gpt-4o-mini").evaluate(FAST)
    output = make_plugin(llm_server, model="gpt-4o-mini").evaluate({**FAST, "model_size_b_params": 8})
    assert output.variants[0].measurement.estimate_basis["model_size_source"] == "set in the form"


def test_prompts_come_from_the_dataset_through_the_template(llm_server):
    prompts = b"question,id\nWhat is 2 + 2?,1\nName a colour.,2\n"
    plugin = make_plugin(llm_server, prompts=prompts)
    plugin.evaluate({**FAST, "warmup_requests": 0, "prompt_template": "Q{{id}}: {{question}}"})
    sent = [r["body"]["messages"][0]["content"] for r in llm_server.received]
    assert sent == ["Q1: What is 2 + 2?", "Q2: Name a colour."]

    with pytest.raises(ValueError, match="no column 'answer'"):
        make_plugin(llm_server, prompts=prompts).evaluate({**FAST, "prompt_template": "{{answer}}"})


def test_the_llm_key_reaches_only_the_llm_endpoint(llm_server, sink, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("AISC_SECRET_MY_LLM_KEY", LLM_KEY)
    monkeypatch.setenv("AISC_SECRET_MONITORING_API_KEY", MONITORING_KEY)
    settings = {"monitoring_endpoint_url": sink.url + "/sandbox-results"}
    plugin = make_plugin(llm_server, secret_key="my_llm_key", settings=settings)
    plugin.evaluate(FAST)

    assert llm_server.received[0]["headers"]["Authorization"] == f"Bearer {LLM_KEY}"
    (event_request,) = sink.received
    assert event_request["headers"]["X-Api-Key"] == MONITORING_KEY
    assert LLM_KEY not in json.dumps(event_request)
    for name, content in plugin.uploaded.items():
        assert LLM_KEY not in content.decode() and MONITORING_KEY not in content.decode(), name
    assert all(LLM_KEY not in r.getMessage() and MONITORING_KEY not in r.getMessage() for r in caplog.records)


def test_one_monitoring_event_with_the_token_unit(llm_server, sink):
    plugin = make_plugin(llm_server, settings={"monitoring_endpoint_url": sink.url + "/sandbox-results"})
    plugin.evaluate({**FAST, "dataset_name": "smoke-prompts"})
    event = sink.received[0]["body"]
    assert event["model"] == "llama3.2:3b" and event["dataset"] == "smoke-prompts"
    assert event["unit"] == "token" and event["measurement_mode"] == "estimated-per-token"
    assert event["estimate_basis"]["method"] == "ecologits"
    assert event["metrics"]["output_tokens"] == 400.0
    record = json.loads(plugin.uploaded["monitoring_export.json"])
    assert record["sent"] == 1


def test_builtin_prompts_get_a_fingerprint_name(llm_server, sink):
    plugin = make_plugin(llm_server, settings={"monitoring_endpoint_url": sink.url + "/r"})
    plugin.evaluate(FAST)
    assert sink.received[0]["body"]["dataset"].startswith("builtin-prompts-20:")


def test_the_llm_key_is_never_sent_to_monitoring_or_electricity_maps(llm_server, sink, monkeypatch):
    calls = []
    monkeypatch.setattr("energy_footprint.core.carbon.fetch_live_intensity", lambda *a, **k: calls.append(a))
    for key in ("MY_LLM_KEY", "MONITORING_API_KEY", "ELECTRICITY_MAPS_API_TOKEN"):
        monkeypatch.setenv(f"AISC_SECRET_{key}", LLM_KEY)
    settings = {"monitoring_endpoint_url": sink.url + "/r", "electricity_maps_zone": "GR"}
    plugin = make_plugin(llm_server, secret_key="my_llm_key", settings=settings)
    output = plugin.evaluate(FAST)

    assert sink.received == [] and calls == []
    report = plugin.uploaded["results_interpretation.md"].decode()
    assert "same secret as the LLM endpoint's API key, so nothing was sent to the monitoring" in report
    assert "Electricity Maps token is the same secret as" in report
    assert "monitoring_export.json" not in plugin.uploaded
    assert output.intensity.source.value == "country-average"


def test_same_machine_is_measured_with_an_idle_baseline(llm_server):
    plugin = make_plugin(llm_server)
    output = plugin.evaluate(
        {
            **FAST,
            "location": "same_machine",
            "idle_baseline_seconds": 2,
            "min_duration_seconds": 0.5,
            "contention_threshold_pct": 100,
        }
    )
    m = output.variants[0].measurement
    measures = rows(plugin, output)

    assert m.estimate_basis is None and not m.measurement_mode.startswith("estimated-per")
    assert m.hardware["tracking_mode"] == "machine"
    assert m.idle_power_w is not None and m.background_cpu_pct == m.idle_cpu_pct
    assert m.duration_s >= 0.5
    assert {"Idle Baseline Power", "Background CPU Load", "Reliable Measurements"} <= set(measures)
    assert "## Estimated, not measured" not in plugin.uploaded["results_interpretation.md"].decode()


@pytest.mark.parametrize(
    ("llm", "match"),
    [
        ({"endpoint_url": "", "model": "m"}, "endpoint URL is required"),
        ({"endpoint_url": "ftp://x/v1", "model": "m"}, "not an http"),
        ({"endpoint_url": "http://127.0.0.1:9/v1", "model": ""}, "Pick the model"),
    ],
)
def test_impossible_llm_inputs_fail_clearly(llm, match):
    plugin = LlmEnergyPlugin()
    plugin.set_input_content("llm", json.dumps({"secret_key": "", **llm}).encode())
    with pytest.raises(ValueError, match=match):
        plugin.evaluate(FAST)


def test_a_failing_endpoint_fails_the_evaluation(llm_server):
    llm_server.mode = "error"
    with pytest.raises(ChatError, match="HTTP 500"):
        make_plugin(llm_server).evaluate(FAST)


def test_charts_follow_the_location_and_unit():
    plugin = LlmEnergyPlugin()
    remote = [v.title for v in plugin.get_metric_visualizations({})]
    assert remote[0] == "Energy per Token (J) - estimated" and not any("Background" in t for t in remote)
    local = plugin.get_metric_visualizations({"location": "same_machine", "functional_unit": "request"})
    assert local[0].metrics == ["Background CPU Load"]
    assert any(v.metrics == ["Energy per Request"] for v in local)
    for v in local:
        assert set(v.metrics) <= set(plugin.get_metrics())
