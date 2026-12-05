"""The ONNX plugin measures on one energy boundary: machine mode with an idle read (R10)."""

from conftest import FAST_CONFIG, load


def test_the_onnx_plugin_measures_in_machine_mode_with_an_idle_read(plugin, classification_sample, quiet_idle):
    load(plugin, classification_sample)
    output = plugin.evaluate({**FAST_CONFIG, "target_feature": "target", "compare_int8": False})
    m = output.variants[0].measurement
    names = {r.name for r in plugin.export_metrics(output)}

    assert output.settings.tracking_mode == "machine"
    assert m.hardware["tracking_mode"] == "machine"
    assert m.idle_power_w is not None and m.gross_energy_kwh is not None
    assert m.gross_energy_kwh >= m.energy_kwh
    assert {"Gross Energy Consumed", "Gross Energy per Inference", "Idle Baseline Power"} <= names
    assert names <= set(plugin.get_metrics())


def test_a_saved_config_with_the_old_tracking_mode_still_loads(plugin):
    config = plugin.validate_config_form_data({**FAST_CONFIG, "tracking_mode": "process"})
    assert not hasattr(config, "tracking_mode")
