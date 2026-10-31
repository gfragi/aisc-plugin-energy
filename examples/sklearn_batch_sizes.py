"""Example for the CLI: one scikit-learn model at three batch sizes.

    uv run energy-footprint measure examples/sklearn_batch_sizes.py:variants

Any Python model works the same way: wrap the call that does the work in a `CallableVariant`, one per
thing you want to compare (batch size, model, precision, gallery size, ...).
"""

from energy_footprint.adapters.callable import CallableVariant


def variants() -> list[CallableVariant]:
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression

    X, y = make_classification(n_samples=1_000, n_features=20, random_state=0)
    model = LogisticRegression(max_iter=1_000).fit(X[:500], y[:500])
    X_test = X[500:]  # 500 unseen rows; one unit = one predicted row

    return [CallableVariant(f"batch={size or 'all'}", model.predict, X_test, batch_size=size) for size in (1, 64, 0)]
