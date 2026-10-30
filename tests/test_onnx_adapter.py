import io

import pandas as pd

from energy_footprint.adapters.onnx_tabular import OnnxModel, OnnxVariant, OnnxWorkload, quantize_int8
from energy_footprint.core import Variant, Workload


def _features(classification_sample) -> tuple[OnnxModel, pd.DataFrame]:
    model, dataset = classification_sample
    df = pd.read_csv(io.BytesIO(dataset)).drop(columns=["target"])
    return OnnxModel(model), df


def test_fp32_and_int8_variants_build_workloads(classification_sample):
    model, features = _features(classification_sample)
    variants = [OnnxVariant("fp32", model, features), OnnxVariant("int8", quantize_int8(model), features)]

    for variant in variants:
        assert isinstance(variant, Variant)
        workload = variant.build()
        assert isinstance(workload, OnnxWorkload)
        assert isinstance(workload, Workload)
        assert workload.unit == "inference"
        assert len(workload.predict()) == len(features)


def test_workload_counts_rows_per_batch(classification_sample):
    model, features = _features(classification_sample)
    workload = OnnxVariant("fp32", model, features, batch_size=64).build()

    batches = workload.batches()
    assert sum(workload.run(batch) for batch in batches) == len(features)
    assert len(batches) == -(-len(features) // 64)
