"""Example for the CLI: one scikit-learn model at three batch sizes, with two quality metrics.

    uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants

Any Python model works the same way: wrap the call that does the work in a `CallableVariant`, one per
thing you want to compare (batch size, model, precision, gallery size, ...). Quality metrics are
optional: a built-in one (`Accuracy`, `R2`) or your own, as a `MetricFunction` or any object with a
`name` and a `score(workload)`.
""" 

from energy_footprint.adapters.callable import CallableVariant
from energy_footprint.core import Accuracy, Comparison, MetricFunction


def variants() -> Comparison:
    import numpy as np
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression

    X, y = make_classification(n_samples=1_000, n_features=20, random_state=0)
    model = LogisticRegression(max_iter=1_000).fit(X[:500], y[:500])
    X_test, y_test = X[500:], y[500:]  # 500 unseen rows; one unit = one predicted row

    def error_rate(workload) -> float:
        # A custom metric: share of wrong predictions, where lower is better
        return float(np.mean(workload.predict() != y_test))

    return Comparison(
        [CallableVariant(f"batch={size or 'all'}", model.predict, X_test, batch_size=size) for size in (1, 64, 0)],
        quality=[Accuracy(y_test), MetricFunction("Error rate", error_rate, higher_is_better=False)],
    )
