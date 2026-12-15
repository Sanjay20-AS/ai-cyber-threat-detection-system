"""Unit tests for src/model_training.py using small synthetic datasets."""

from pathlib import Path

import numpy as np
import pytest

from src.model_training import (
    load_model,
    load_processed_split,
    save_model,
    train_isolation_forest,
    train_logistic_regression,
    train_random_forest,
)


def test_load_processed_split_validates_and_loads(tmp_path: Path) -> None:
    npz_path = tmp_path / "split.npz"
    X = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    y = np.array([0, 1], dtype=np.int64)
    np.savez_compressed(npz_path, X=X, y=y)

    X_loaded, y_loaded = load_processed_split(npz_path)
    assert X_loaded.shape == (2, 2)
    assert y_loaded.shape == (2,)


def test_load_processed_split_rejects_nan(tmp_path: Path) -> None:
    npz_path = tmp_path / "bad.npz"
    X = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    y = np.array([0, 1], dtype=np.int64)
    np.savez_compressed(npz_path, X=X, y=y)

    with pytest.raises(ValueError, match="NaN or Inf"):
        load_processed_split(npz_path)


def test_train_models_and_persistence(tmp_path: Path) -> None:
    rng = np.random.RandomState(42)
    X = rng.randn(60, 4).astype(np.float32)
    y = np.array([0] * 30 + [1] * 15 + [2] * 15, dtype=np.int64)

    lr, lr_meta = train_logistic_regression(X, y, max_iter=50)
    assert lr.predict(X).shape == (60,)
    assert lr_meta["model_type"] == "LogisticRegression"

    rf, rf_meta = train_random_forest(X, y, n_estimators=10, max_depth=5, n_jobs=1)
    assert rf.predict(X).shape == (60,)
    assert rf_meta["model_type"] == "RandomForestClassifier"

    iso, iso_meta = train_isolation_forest(
        X, y, benign_label_id=0, max_benign_samples=20, n_estimators=10, n_jobs=1
    )
    assert iso_meta["samples_fitted"] == 20
    assert iso.decision_function(X).shape == (60,)

    saved = save_model(rf, tmp_path / "rf.joblib")
    loaded = load_model(saved)
    np.testing.assert_array_equal(loaded.predict(X), rf.predict(X))
