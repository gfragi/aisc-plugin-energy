"""Create small sample ONNX models and CSV test datasets for trying out the plugin.

Usage: uv run python scripts/make_sample_data.py [output_dir]   (default: datasets/)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from skl2onnx import to_onnx
from sklearn.datasets import make_classification, make_regression
from sklearn.neural_network import MLPClassifier, MLPRegressor


def make_classification_sample(rows: int = 2000, seed: int = 0) -> tuple[bytes, pd.DataFrame]:
    X, y = make_classification(n_samples=rows * 2, n_features=12, n_informative=8, flip_y=0.05, random_state=seed)
    X = X.astype(np.float32)
    # Train on one half, ship the other half as the unseen test dataset
    model = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=300, random_state=seed).fit(X[rows:], y[rows:])
    X, y = X[:rows], y[:rows]
    onnx_model = to_onnx(model, X[:1], options={id(model): {"zipmap": False}})
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    df["target"] = y
    return onnx_model.SerializeToString(), df


def make_regression_sample(rows: int = 2000, seed: int = 0) -> tuple[bytes, pd.DataFrame]:
    X, y = make_regression(n_samples=rows * 2, n_features=8, noise=5.0, random_state=seed)
    X = X.astype(np.float32)
    model = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=500, random_state=seed).fit(X[rows:], y[rows:])
    X, y = X[:rows], y[:rows]
    onnx_model = to_onnx(model, X[:1])
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    df["target"] = y
    return onnx_model.SerializeToString(), df


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "datasets")
    out.mkdir(parents=True, exist_ok=True)
    for name, make in (("classification", make_classification_sample), ("regression", make_regression_sample)):
        model, df = make()
        (out / f"{name}_mlp.onnx").write_bytes(model)
        df.to_csv(out / f"{name}_test.csv", index=False)
        print(f"Wrote {out / f'{name}_mlp.onnx'} and {out / f'{name}_test.csv'}")


if __name__ == "__main__":
    main()
