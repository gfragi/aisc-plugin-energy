import pytest

from make_sample_data import make_classification_sample, make_regression_sample
from energy_footprint import InferenceEnergyPlugin

# Keep measurements short in tests
FAST_CONFIG = {"warmup_runs": 1, "repetitions": 3, "min_duration_seconds": 0.2}


@pytest.fixture(scope="session")
def classification_sample() -> tuple[bytes, bytes]:
    model, df = make_classification_sample(rows=500)
    return model, df.to_csv(index=False).encode()


@pytest.fixture(scope="session")
def regression_sample() -> tuple[bytes, bytes]:
    model, df = make_regression_sample(rows=500)
    return model, df.to_csv(index=False).encode()


@pytest.fixture
def plugin() -> InferenceEnergyPlugin:
    return InferenceEnergyPlugin()


def load(plugin: InferenceEnergyPlugin, sample: tuple[bytes, bytes]) -> InferenceEnergyPlugin:
    model, dataset = sample
    plugin.set_input_content("model", model)
    plugin.set_input_content("test-dataset", dataset)
    return plugin
