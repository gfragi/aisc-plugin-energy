import numpy as np
import pandas as pd
import pytest

from energy_footprint.adapters.callable import CallableVariant, CallableWorkload, split_batches
from energy_footprint.core import TrackerSettings, Variant, Workload, measure_variants


@pytest.mark.parametrize(
    "data",
    [
        list(range(10)),
        np.arange(10),
        # A non-default index: batches must be positional, not by label
        pd.DataFrame({"x": range(10)}, index=range(100, 110)),
    ],
    ids=["list", "numpy", "dataframe"],
)
def test_batches_cover_every_item_in_order(data):
    batches = split_batches(data, batch_size=3)

    assert [len(b) for b in batches] == [3, 3, 3, 1]
    flat = [int(v) for b in batches for v in (b["x"] if isinstance(b, pd.DataFrame) else b)]
    assert flat == list(range(10))


def test_batch_size_zero_is_one_batch():
    assert [len(b) for b in split_batches(list(range(7)), batch_size=0)] == [7]


def test_variant_builds_a_workload_that_counts_units():
    calls = []
    variant = CallableVariant("probes", calls.append, list(range(10)), batch_size=4, unit="search")

    assert isinstance(variant, Variant)
    workload = variant.build()
    assert isinstance(workload, CallableWorkload) and isinstance(workload, Workload)
    assert workload.unit == "search"
    assert sum(workload.run(batch) for batch in workload.batches()) == 10
    assert [len(c) for c in calls] == [4, 4, 2]


def test_custom_count():
    # e.g. each batch item stands for 2 units of work
    workload = CallableVariant("pairs", lambda batch: None, list(range(6)), count=lambda b: 2 * len(b)).build()
    assert workload.run(workload.batches()[0]) == 12


def test_empty_data_is_rejected():
    with pytest.raises(ValueError, match="no data"):
        CallableVariant("empty", print, []).build()


def test_measured_end_to_end_with_prepare_outside_the_measurement():
    prepared = []
    variants = [
        CallableVariant(f"batch={size}", sum, list(range(100)), batch_size=size, prepare=lambda: prepared.append(1))
        for size in (1, 10, 0)
    ]

    outputs = measure_variants(
        variants, TrackerSettings(country_iso_code="LUX"), warmup_runs=1, repetitions=3, min_duration_s=0.1
    )

    assert [o.measurement.variant for o in outputs] == ["batch=1", "batch=10", "batch=0"]
    assert len(prepared) == 3  # once per variant
    for o in outputs:
        m = o.measurement
        assert m.units == m.passes * 100
        assert m.rows == 100
        assert m.unit == "inference"
        assert m.energy_uj_per_inference > 0
