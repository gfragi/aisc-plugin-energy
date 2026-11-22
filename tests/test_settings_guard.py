"""Impossible project settings are ignored, and a secret never reaches a service it wasn't meant for.

Found in AISC: a project setting dropdown can point at any value of the right type, e.g. the monitoring
URL picked as the Electricity Maps zone and the monitoring key as its token.
"""

import io

import pandas as pd
import pytest
from conftest import FAST_CONFIG, load

from energy_footprint.core.carbon import IntensitySource, resolve_intensity, valid_zone

URL = "http://10.0.0.1:8088/v1/sandbox-results"
MONITORING_KEY = "monitoring-key-not-real"


@pytest.fixture
def no_live_lookup(monkeypatch):
    """Fails the test if anything calls Electricity Maps."""

    def fail(token, zone, timeout=None):
        raise AssertionError(f"Electricity Maps was called with zone {zone!r}")

    monkeypatch.setattr("energy_footprint.core.carbon.fetch_live_intensity", fail)


def _run(plugin, sample, settings, secrets, monkeypatch, config=None):
    uploaded = {}
    plugin._set_artifact_callback(lambda name, content: uploaded.update({name: content}))
    plugin._set_project_settings(settings)
    for key, value in secrets.items():
        monkeypatch.setenv(f"AISC_SECRET_{key.upper()}", value)
    load(plugin, sample)
    output = plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "compare_int8": False, **(config or {})})
    return output, uploaded["results_interpretation.md"].decode()


@pytest.mark.parametrize("zone", ["GR", "DE", "US-CAL-CISO", "IT-NO", "gr"])
def test_valid_zones(zone):
    assert valid_zone(zone)


@pytest.mark.parametrize("zone", [URL, "", None, "G", "GR/1", "GR:8088", "LU LU", "a-very-long-zone-name-x-y-z"])
def test_invalid_zones(zone):
    assert not valid_zone(zone)


def test_core_never_sends_the_token_with_an_invalid_zone(no_live_lookup):
    assert resolve_intensity(None, "token", URL).source == IntensitySource.COUNTRY_AVERAGE


def test_the_aisc_mistake_is_caught(plugin, classification_sample, monkeypatch, no_live_lookup):
    """The monitoring URL picked for country, region and zone, and the monitoring key for the token."""
    settings = {
        "energy_country_iso_code": URL,
        "energy_region": URL,
        "electricity_maps_zone": URL,
    }
    secrets = {"electricity_maps_api_token": MONITORING_KEY, "monitoring_api_key": MONITORING_KEY}
    output, report = _run(plugin, classification_sample, settings, secrets, monkeypatch)

    assert output.settings.country_iso_code == "LUX" and output.settings.region is None
    assert output.intensity.source == IntensitySource.COUNTRY_AVERAGE
    assert report.count("**Setting ignored**") == 4  # country, region, zone, shared secret
    assert "is not a 3-letter country code" in report and "is not a zone code" in report
    assert MONITORING_KEY not in report


def test_same_secret_for_both_services_is_not_sent(plugin, classification_sample, monkeypatch, no_live_lookup):
    secrets = {"electricity_maps_api_token": MONITORING_KEY, "monitoring_api_key": MONITORING_KEY}
    output, report = _run(plugin, classification_sample, {"electricity_maps_zone": "GR"}, secrets, monkeypatch)

    assert output.intensity.source == IntensitySource.COUNTRY_AVERAGE
    assert "same secret as the monitoring API key" in report


def test_valid_settings_still_work(plugin, classification_sample, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "energy_footprint.core.carbon.fetch_live_intensity",
        lambda token, zone, timeout=None: calls.append(zone) or 250.0,
    )
    settings = {"energy_country_iso_code": "grc", "energy_region": "california", "electricity_maps_zone": "GR"}
    secrets = {"electricity_maps_api_token": "em-token", "monitoring_api_key": MONITORING_KEY}
    output, report = _run(plugin, classification_sample, settings, secrets, monkeypatch)

    assert calls == ["GR"] and output.intensity.source == IntensitySource.ELECTRICITY_MAPS_LIVE
    assert output.settings.country_iso_code == "GRC" and output.settings.region == "california"
    assert "Setting ignored" not in report


def test_a_non_http_monitoring_url_sends_nothing(plugin, classification_sample, monkeypatch):
    _, report = _run(plugin, classification_sample, {"monitoring_endpoint_url": "GRC"}, {}, monkeypatch)
    assert "is not an http(s) URL; nothing was sent" in report


def test_missing_target_column_is_named(plugin, classification_sample):
    load(plugin, classification_sample)
    with pytest.raises(ValueError) as error:
        plugin.evaluate({**FAST_CONFIG, "compare_int8": False})  # no target column set

    message = str(error.value)
    assert "set Target Column to 'target'" in message.replace("Set", "set")
    assert "target excluded" not in message


def test_mismatch_without_a_label_column_keeps_the_plain_message(plugin, classification_sample):
    model, dataset = classification_sample
    df = pd.read_csv(io.BytesIO(dataset)).rename(columns={"target": "outcome"})
    plugin.set_input_content("model", model)
    plugin.set_input_content("test-dataset", df.to_csv(index=False).encode())
    with pytest.raises(ValueError) as error:
        plugin.evaluate({**FAST_CONFIG, "compare_int8": False})

    assert "don't match" in str(error.value) and "Target Column" not in str(error.value)
