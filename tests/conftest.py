import pytest
from make_sample_data import make_classification_sample, make_regression_sample

from aisc_plugin_energy import InferenceEnergyPlugin

# Keep measurements short in tests
FAST_CONFIG = {"warmup_runs": 1, "repetitions": 3, "min_duration_seconds": 0.2, "idle_baseline_seconds": 2}


@pytest.fixture(scope="session")
def classification_sample() -> tuple[bytes, bytes]:
    model, df = make_classification_sample(rows=500)
    return model, df.to_csv(index=False).encode()


@pytest.fixture(scope="session")
def regression_sample() -> tuple[bytes, bytes]:
    model, df = make_regression_sample(rows=500)
    return model, df.to_csv(index=False).encode()


@pytest.fixture
def quiet_idle(monkeypatch):
    """A fixed, quiet idle reading, so a test of the plumbing doesn't depend on what the desktop does while idle.

    A real 2 s idle read on a busy desktop can come out as high as a 0.2 s run's reading, which floors the
    energy above idle to 0 (that case is tested on its own in test_energy_boundary.py).
    """
    from energy_footprint.core import run
    from energy_footprint.core.measure import IdleBaseline

    baseline = IdleBaseline(machine_cpu_pct=1.0, power_w=0.01, duration_s=2.0, cpu_power_w=0.008, ram_power_w=0.002)
    monkeypatch.setattr(run, "idle_baseline", lambda settings, seconds: baseline)
    return baseline


@pytest.fixture
def plugin() -> InferenceEnergyPlugin:
    return InferenceEnergyPlugin()


def load(plugin: InferenceEnergyPlugin, sample: tuple[bytes, bytes]) -> InferenceEnergyPlugin:
    model, dataset = sample
    plugin.set_input_content("model", model)
    plugin.set_input_content("test-dataset", dataset)
    return plugin
