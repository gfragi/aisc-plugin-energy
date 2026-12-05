"""The plugin's config form, the AISC worker's power-meter check and the demo script."""

import pytest

from aisc_plugin_energy.aisc_form import ConfigForm


def test_config_validation():
    config = ConfigForm.model_validate({"target_feature": "", "country_iso_code": "grc"})
    assert config.target_feature is None and config.country_iso_code == "GRC"
    with pytest.raises(ValueError):
        ConfigForm.model_validate({"country_iso_code": "GR"})


def test_check_power_meters_runs(capsys):
    import check_power_meters

    check_power_meters.main()
    assert "Expected measurement_mode:" in capsys.readouterr().out


def test_demo_runs_one_config(classification_sample):
    from conftest import FAST_CONFIG
    from demo import run_plugin, verdict

    model, dataset = classification_sample
    measures, report = run_plugin(model, dataset, {**FAST_CONFIG, "target_feature": "target"})
    assert {m.name for m in measures} >= {"Energy Savings vs FP32", "Reliable Measurements"}
    assert "erdict" in verdict(report)
