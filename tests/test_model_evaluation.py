"""Unit tests for src/model_evaluation.py."""

from pathlib import Path

import numpy as np

from src.model_evaluation import (
    calibrate_isolation_forest_threshold,
    evaluate_isolation_forest,
    evaluate_multiclass,
    plot_confusion_matrix,
)
from src.model_training import train_isolation_forest, train_random_forest


def test_evaluate_multiclass_and_plot(tmp_path: Path) -> None:
    rng = np.random.RandomState(42)
    X = rng.randn(40, 4).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    id_to_label = {"0": "BENIGN", "1": "DDoS"}

    rf, _ = train_random_forest(X, y, n_estimators=10, max_depth=5, n_jobs=1)
    metrics = evaluate_multiclass(rf, X, y, id_to_label)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 2
    assert "BENIGN" in metrics["classification_report"]

    out_png = plot_confusion_matrix(
        metrics["confusion_matrix"],
        ["BENIGN", "DDoS"],
        "Test CM",
        tmp_path / "cm.png",
    )
    assert out_png.exists()


def test_isolation_forest_calibration_and_eval() -> None:
    rng = np.random.RandomState(42)
    X = np.vstack([rng.randn(40, 4), rng.randn(10, 4) + 5.0]).astype(np.float32)
    y = np.array([0] * 40 + [1] * 10, dtype=np.int64)

    iso, _ = train_isolation_forest(
        X, y, benign_label_id=0, max_benign_samples=30, n_estimators=10, n_jobs=1
    )
    calib = calibrate_isolation_forest_threshold(iso, X, y, benign_label_id=0)
    assert "selected_threshold" in calib

    res = evaluate_isolation_forest(
        iso, X, y, threshold=calib["selected_threshold"], benign_label_id=0
    )
    assert len(res["confusion_matrix"]) == 2
    assert 0.0 <= res["binary_f1"] <= 1.0
