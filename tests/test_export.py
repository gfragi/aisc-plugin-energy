"""Events for an external monitoring system (R8): payload shape, names and times."""

import importlib
import json
import re

from energy_footprint.core import (
    EvaluationOutput,
    MeasurementResult,
    QualityResult,
    ResolvedIntensity,
    TrackerSettings,
    VariantOutput,
)
from energy_footprint.core.carbon import IntensitySource
from energy_footprint.core.export import METRIC_KEYS, build_events, fingerprint, slug

measure_module = importlib.import_module("energy_footprint.core.measure")
ISO_UTC = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")


def _m(variant, energy_kwh, background, started, ended):
    return MeasurementResult(
        variant, 10, 100, 1.0, energy_kwh, energy_kwh, 0.0, 0.0, 1e-6, 50.0, "estimated-tdp", False,
        background, 10.0, [0.001] * 10, started_at=started, ended_at=ended,
    )  # fmt: skip


def _output():
    return EvaluationOutput(
        ResolvedIntensity(IntensitySource.COUNTRY_AVERAGE),
        [
            VariantOutput(
                _m("fp32", 2e-6, 3, "2026-11-08T17:00:00.000Z", "2026-11-08T17:00:05.000Z"),
                qualities=[QualityResult(None, "Accuracy", 0.937), QualityResult(None, "R²", 0.5)],
            ),
            VariantOutput(
                _m("int8", 1e-6, 40, "2026-11-08T17:00:06.000Z", "2026-11-08T17:00:11.000Z"),
                QualityResult(None, "Accuracy", 0.936),
            ),
        ],
    )


def _events():
    return build_events(_output(), run_id="run-1", model="onnx:3f9a2c1b", dataset="csv:91c0e4aa", version="0.2.0")


def test_one_event_per_variant_with_the_sandbox_fields():
    events = _events()

    assert [e["variant"] for e in events] == ["fp32", "int8"]
    for e in events:
        assert {"run_id", "model", "dataset", "started_at", "ended_at", "metrics"} <= set(e)
        assert e["run_id"] == "run-1" and e["source"] == "energy-footprint" and e["source_version"] == "0.2.0"
        # The run's span: first start to last end, the same on every event
        assert (e["started_at"], e["ended_at"]) == ("2026-11-08T17:00:00.000Z", "2026-11-08T17:00:11.000Z")
        assert set(METRIC_KEYS) <= set(e["metrics"])


def test_metrics_are_plain_numbers_and_honest_labels():
    fp32, int8 = _events()

    assert fp32["metrics"]["energy_uj_per_inference"] == 2e-6 * 3.6e12 / 1000
    assert fp32["metrics"]["accuracy"] == 0.937 and fp32["metrics"]["r2"] == 0.5
    assert "energy_savings_vs_fp32_pct" not in fp32["metrics"]
    assert int8["metrics"]["energy_savings_vs_fp32_pct"] == 50.0
    assert fp32["reliable"] is True and int8["reliable"] is False
    assert fp32["unit"] == "inference" and fp32["measurement_mode"] == "estimated-tdp"
    assert fp32["intensity_source"] == "country-average"
    # Serialises without custom encoders, and flattens to clean keys
    body = json.loads(json.dumps(fp32))
    assert all(isinstance(v, int | float) for v in body["metrics"].values())


def test_slug_and_fingerprint():
    assert slug("Accuracy") == "accuracy"
    assert slug("R²") == "r2"
    assert slug("FNMR@FMR=1e-4") == "fnmr_fmr_1e_4"
    assert slug("Error rate") == "error_rate"
    assert slug("!!!") == "metric"
    assert fingerprint("onnx", b"model bytes") == fingerprint("onnx", b"model bytes")
    assert re.fullmatch(r"onnx:[0-9a-f]{8}", fingerprint("onnx", b"model bytes"))


def test_quality_metric_named_like_a_figure_is_prefixed():
    output = _output()
    output.variants[0].qualities.append(QualityResult(None, "Throughput", 1.0))
    metrics = build_events(output, run_id="r", model="m", dataset="d", version="v")[0]["metrics"]

    assert metrics["quality_throughput"] == 1.0
    assert metrics["throughput"] == output.variants[0].measurement.throughput  # the measured figure is kept


class _Tiny:
    unit = "op"

    def prepare(self):
        pass

    def batches(self):
        return [1]

    def run(self, batch):
        return 1


def test_measure_records_the_measured_window_in_utc():
    m = measure_module.measure(
        _Tiny(), TrackerSettings("LUX"), variant="t", warmup_runs=0, repetitions=1, min_duration_s=0.05
    )

    assert ISO_UTC.match(m.started_at) and ISO_UTC.match(m.ended_at)
    assert m.started_at < m.ended_at
    assert "started_at" not in m.summary() and "ended_at" not in m.summary()


# ---------------------------------------------------------------- sending, against a local test server

import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from energy_footprint.core.export import send_events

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


def test_each_event_is_posted_with_the_key_header(server):
    events = _events()
    result = send_events(events, server.url, KEY)

    assert (result.sent, result.failed) == (2, 0)
    assert [r["body"] for r in server.received] == events
    assert all(r["path"] == "/v1/sandbox-results" for r in server.received)
    assert all(r["headers"]["X-Api-Key"] == KEY for r in server.received)
    assert all(r["headers"]["Content-Type"] == "application/json" for r in server.received)


def test_server_errors_are_retried_once_and_client_errors_are_not(server):
    server.statuses.extend([503, 200, 401])
    result = send_events(_events(), server.url, KEY)

    assert [r["status"] for r in result.results] == [200, 401]
    assert len(server.received) == 3  # fp32 twice (503, then 200), int8 once (401, not retried)
    assert (result.sent, result.failed) == (1, 1) and result.first_error == "HTTP 401"


def test_unreachable_and_slow_endpoints_fail_without_raising(server):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]
    unreachable = send_events(_events(), f"http://127.0.0.1:{closed_port}/x", KEY, timeout=1)
    assert unreachable.failed == 2 and "ConnectionError" in unreachable.first_error

    server.statuses.extend(["slow", "slow"])
    slow = send_events(_events()[:1], server.url, KEY, timeout=0.2)
    assert slow.failed == 1 and "Timeout" in slow.first_error


def test_the_key_is_never_logged_or_returned(server, caplog):
    server.statuses.extend([500, 500])
    with caplog.at_level(logging.DEBUG):
        result = send_events(_events()[:1], server.url, KEY)

    assert result.failed == 1
    assert KEY not in caplog.text
    assert KEY not in json.dumps(result.results) and KEY not in result.url


def test_no_key_sends_no_key_header(server):
    send_events(_events()[:1], server.url, None)
    assert "X-Api-Key" not in server.received[0]["headers"]
