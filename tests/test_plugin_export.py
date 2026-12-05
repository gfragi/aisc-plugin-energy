"""The AISC plugin sends monitoring events after measuring (R8). Event shape and sending: energy-footprint."""

import json
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

KEY = "test-key-not-real"


@pytest.fixture
def server():
    """A local endpoint that records requests and answers with the statuses queued in `server.statuses`."""
    received, statuses = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append({"path": self.path, "headers": dict(self.headers), "body": json.loads(body)})
            status = statuses.pop(0) if statuses else 200
            if status == "slow":
                time.sleep(1.0)
                status = 200
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/v1/sandbox-results"
    httpd.received, httpd.statuses = received, statuses
    yield httpd
    httpd.shutdown()


# The plugin's 0.2 s runs here get a fixed, quiet idle reading (see conftest.quiet_idle): a noisy real one can
# floor the energy above idle to 0, and these tests check what is sent, not the measurement.
@pytest.fixture(autouse=True)
def _quiet_idle_for_plugin_runs(request):
    if "plugin" in request.fixturenames:
        request.getfixturevalue("quiet_idle")


def _run_plugin(plugin, sample, settings, config=None):
    from conftest import FAST_CONFIG, load

    uploaded = {}
    plugin._set_artifact_callback(lambda name, content: uploaded.update({name: content}))
    plugin._set_project_settings(settings)
    load(plugin, sample)
    plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "contention_threshold_pct": 100, **(config or {})})
    return uploaded


def test_plugin_sends_one_event_per_variant(plugin, classification_sample, server, monkeypatch):
    monkeypatch.setenv("AISC_SECRET_MONITORING_API_KEY", KEY)
    uploaded = _run_plugin(plugin, classification_sample, {"monitoring_endpoint_url": server.url})

    bodies = [r["body"] for r in server.received]
    assert [b["variant"] for b in bodies] == ["fp32", "int8"]
    assert len({b["run_id"] for b in bodies}) == 1
    assert all(r["headers"]["X-Api-Key"] == KEY for r in server.received)
    assert re.fullmatch(r"onnx:[0-9a-f]{8}", bodies[0]["model"])
    assert re.fullmatch(r"table-500x13:[0-9a-f]{8}", bodies[0]["dataset"])
    assert bodies[0]["metrics"]["accuracy"] > 0.5 and "energy_savings_vs_fp32_pct" in bodies[1]["metrics"]

    record = json.loads(uploaded["monitoring_export.json"])
    assert (record["sent"], record["failed"]) == (2, 0) and record["events"] == bodies
    assert KEY not in uploaded["monitoring_export.json"].decode()
    assert "**Monitoring export**: sent 2 events to" in uploaded["results_interpretation.md"].decode()


def test_plugin_uses_the_names_from_the_form(plugin, classification_sample, server):
    _run_plugin(
        plugin,
        classification_sample,
        {"monitoring_endpoint_url": server.url},
        {"compare_int8": False, "model_name": "credit-mlp-v2", "dataset_name": "credit-test"},
    )
    assert (server.received[0]["body"]["model"], server.received[0]["body"]["dataset"]) == (
        "credit-mlp-v2",
        "credit-test",
    )


def test_plugin_sends_nothing_without_an_endpoint_or_when_switched_off(plugin, classification_sample, server):
    uploaded = _run_plugin(plugin, classification_sample, {})
    assert "monitoring_export.json" not in uploaded
    assert "Monitoring export" not in uploaded["results_interpretation.md"].decode()

    off = _run_plugin(
        plugin, classification_sample, {"monitoring_endpoint_url": server.url}, {"send_to_monitoring": False}
    )
    assert not server.received and "monitoring_export.json" not in off


def test_a_failed_send_keeps_the_evaluation(plugin, classification_sample):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{s.getsockname()[1]}/v1/sandbox-results"
    uploaded = _run_plugin(plugin, classification_sample, {"monitoring_endpoint_url": closed}, {"compare_int8": False})

    record = json.loads(uploaded["monitoring_export.json"])
    assert (record["sent"], record["failed"]) == (0, 1)
    assert "could not be sent" in uploaded["results_interpretation.md"].decode()
    assert {"energy_summary.csv", "energy_report.json"} <= set(uploaded)
