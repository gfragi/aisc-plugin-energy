"""Any Python function as a workload: a model's predict, an SDK call, a request to a served model.

`CallableVariant("batch=64", model.predict, X, batch_size=64)` measures `model.predict` over `X` in
batches of 64 rows, one unit per row. Use `unit` and `count` for other functional units, e.g.
`unit="search", count=lambda batch: len(batch)` for one search per probe in the batch.

For very fast functions (under about a microsecond per call), the harness's own timing is a large share of
each call. Let one batch do many units, e.g. a larger `batch_size`, so the per-call overhead is spread out.
"""

from collections.abc import Callable, Sized
from typing import Any

from .onnx_tabular import batch_slices


def split_batches(data: Any, batch_size: int = 0) -> list[Any]:
    """Split a list, array or DataFrame into batches of `batch_size` items; 0 means one batch."""
    rows = len(data)
    take = data.iloc.__getitem__ if hasattr(data, "iloc") else data.__getitem__
    return [take(part) for part in batch_slices(rows, batch_size)]


class CallableWorkload:
    """Calls `fn(batch)` for every batch; each call completes `count(batch)` units."""

    def __init__(
        self,
        fn: Callable[[Any], Any],
        batches: list[Any],
        *,
        unit: str = "inference",
        count: Callable[[Any], int] = len,
        prepare: Callable[[], None] | None = None,
        data: Any = None,
    ):
        self.fn = fn
        self._batches = batches
        self.data = data
        self.unit = unit
        self.count = count
        self._prepare = prepare

    def prepare(self) -> None:
        if self._prepare is not None:
            self._prepare()

    def batches(self) -> list[Any]:
        return self._batches

    def run(self, batch: Any) -> int:
        self.fn(batch)
        return self.count(batch)

    def predict(self) -> Any:
        """`fn` over all the data at once, for quality metrics; runs outside the measurement."""
        if self.data is None:
            raise ValueError("This workload has no data to predict on")
        return self.fn(self.data)


class CallableVariant:
    """A function to measure over some data, e.g. one model, batch size or gallery size among several."""

    def __init__(
        self,
        name: str,
        fn: Callable[[Any], Any],
        data: Sized,
        *,
        batch_size: int = 0,
        unit: str = "inference",
        count: Callable[[Any], int] = len,
        prepare: Callable[[], None] | None = None,
    ):
        self.name = name
        self.fn = fn
        self.data = data
        self.batch_size = batch_size
        self.unit = unit
        self.count = count
        self.prepare = prepare

    def build(self) -> CallableWorkload:
        if len(self.data) == 0:
            raise ValueError(f"Variant '{self.name}' has no data to measure")
        return CallableWorkload(
            self.fn,
            split_batches(self.data, self.batch_size),
            unit=self.unit,
            count=self.count,
            prepare=self.prepare,
            data=self.data,
        )
