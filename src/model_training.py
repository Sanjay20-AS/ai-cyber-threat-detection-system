"""Model loading, training, and persistence utilities for Phase 4."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


def load_processed_split(npz_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate a processed ``.npz`` dataset split."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Processed split not found: {path}")

    data = np.load(path)
    X = data["X"]
    y = data["y"]

    if X.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got shape {X.shape}")
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError(
            f"Target shape {y.shape} does not match feature rows {X.shape[0]}"
        )
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError(f"NaN or Inf values found in {path}")

    return X, y


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_iter: int = 200,
    class_weight: str | None = "balanced",
    random_state: int = 42,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Train a multiclass Logistic Regression baseline and record convergence info."""
    model = LogisticRegression(
        solver="lbfgs",
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
    )
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    elapsed = round(time.perf_counter() - start, 2)

    conv_warnings = [
        str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    meta = {
        "model_type": "LogisticRegression",
        "solver": "lbfgs",
        "max_iter": max_iter,
        "class_weight": class_weight,
        "random_state": random_state,
        "training_time_sec": elapsed,
        "convergence_warnings": conv_warnings,
        "n_iter": [int(x) for x in getattr(model, "n_iter_", [])],
    }
    return model, meta


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int | None = 25,
    min_samples_leaf: int = 2,
    class_weight: str | None = "balanced_subsample",
    random_state: int = 42,
    n_jobs: int = -1,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Train a multiclass Random Forest classifier on training data."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    start = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = round(time.perf_counter() - start, 2)

    meta = {
        "model_type": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "class_weight": class_weight,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "training_time_sec": elapsed,
    }
    return model, meta


def train_isolation_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    benign_label_id: int = 0,
    max_benign_samples: int | None = 200_000,
    n_estimators: int = 100,
    contamination: str | float = "auto",
    random_state: int = 42,
    n_jobs: int = -1,
) -> tuple[IsolationForest, dict[str, Any]]:
    """Train an Isolation Forest on benign-only training samples."""
    benign_mask = y_train == benign_label_id
    X_benign = X_train[benign_mask]
    total_benign = len(X_benign)
    if total_benign == 0:
        raise ValueError("No benign samples found in training data.")

    if max_benign_samples is not None and total_benign > max_benign_samples:
        rng = np.random.RandomState(random_state)
        indices = rng.choice(total_benign, size=max_benign_samples, replace=False)
        X_fit = X_benign[indices]
    else:
        X_fit = X_benign

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    start = time.perf_counter()
    model.fit(X_fit)
    elapsed = round(time.perf_counter() - start, 2)

    meta = {
        "model_type": "IsolationForest",
        "strategy": "benign_only_novelty_detection",
        "benign_label_id": benign_label_id,
        "total_benign_train": int(total_benign),
        "samples_fitted": int(len(X_fit)),
        "n_estimators": n_estimators,
        "contamination": contamination,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "training_time_sec": elapsed,
    }
    return model, meta


def save_model(model: Any, path: str | Path) -> Path:
    """Persist a trained model using joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    return out_path


def load_model(path: str | Path) -> Any:
    """Load a persisted model using joblib."""
    return joblib.load(Path(path))
