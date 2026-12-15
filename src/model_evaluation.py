"""Model evaluation, threshold calibration, and visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_multiclass(
    model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    id_to_label: dict[str, str],
) -> dict[str, Any]:
    """Evaluate a supervised multiclass classifier."""
    y_pred = model.predict(X)
    label_ids = sorted(int(k) for k in id_to_label.keys())
    target_names = [id_to_label[str(i)] for i in label_ids]

    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "weighted_precision": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            6,
        ),
        "weighted_recall": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def calibrate_isolation_forest_threshold(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    benign_label_id: int = 0,
    percentiles: tuple[float, ...] = (1.0, 2.5, 5.0, 10.0, 15.0, 20.0),
) -> dict[str, Any]:
    """Calibrate anomaly score threshold on validation data only."""
    scores = model.decision_function(X_val)
    y_bin = (y_val != benign_label_id).astype(int)
    benign_scores = scores[y_bin == 0]

    best_f1 = -1.0
    best_thresh = 0.0
    best_pct = 0.0
    candidates: list[dict[str, float]] = []

    for pct in percentiles:
        thresh = float(np.percentile(benign_scores, pct))
        y_pred_bin = (scores < thresh).astype(int)
        f1 = float(f1_score(y_bin, y_pred_bin, zero_division=0))
        candidates.append(
            {"benign_percentile": pct, "threshold": round(thresh, 6), "val_f1": round(f1, 6)}
        )
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            best_pct = pct

    return {
        "selected_threshold": round(best_thresh, 6),
        "selected_benign_percentile": best_pct,
        "best_val_binary_f1": round(best_f1, 6),
        "candidates": candidates,
    }


def evaluate_isolation_forest(
    model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    benign_label_id: int = 0,
) -> dict[str, Any]:
    """Evaluate Isolation Forest binary normal/anomaly performance at a given threshold."""
    scores = model.decision_function(X)
    y_bin = (y_true != benign_label_id).astype(int)
    y_pred_bin = (scores < threshold).astype(int)

    cm = confusion_matrix(y_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(y_bin, y_pred_bin)), 6),
        "binary_precision": round(
            float(precision_score(y_bin, y_pred_bin, zero_division=0)), 6
        ),
        "binary_recall": round(
            float(recall_score(y_bin, y_pred_bin, zero_division=0)), 6
        ),
        "binary_f1": round(float(f1_score(y_bin, y_pred_bin, zero_division=0)), 6),
        "false_positive_rate": round(fpr, 6),
        "false_negative_rate": round(fnr, 6),
        "confusion_matrix": cm.tolist(),
        "score_summary": {
            "normal_mean": round(float(scores[y_bin == 0].mean()), 6),
            "normal_std": round(float(scores[y_bin == 0].std()), 6),
            "anomaly_mean": round(float(scores[y_bin == 1].mean()), 6),
            "anomaly_std": round(float(scores[y_bin == 1].std()), 6),
        },
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    title: str,
    output_path: str | Path,
    normalize: bool = True,
) -> Path:
    """Save a confusion matrix heatmap PNG."""
    cm_arr = np.asarray(cm, dtype=float)
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0)
        fmt = ".2f"
    else:
        cm_plot = cm_arr
        fmt = ".0f"

    fig_size = (12, 10) if len(labels) > 4 else (6, 5)
    fig, ax = plt.subplots(figsize=fig_size)
    sns.heatmap(
        cm_plot,
        annot=len(labels) <= 15,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
