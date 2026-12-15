"""Phase 4 model training, validation selection, and final test evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path

from src.model_evaluation import (
    calibrate_isolation_forest_threshold,
    evaluate_isolation_forest,
    evaluate_multiclass,
    plot_confusion_matrix,
)
from src.model_training import (
    load_processed_split,
    save_model,
    train_isolation_forest,
    train_logistic_regression,
    train_random_forest,
)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    eval_dir = project_root / "reports" / "evaluation"
    fig_dir = project_root / "reports" / "figures"

    eval_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    mapping = json.loads((models_dir / "label_mapping.json").read_text(encoding="utf-8"))
    id_to_label = mapping["id_to_label"]
    benign_id = int(mapping["label_to_id"]["BENIGN"])
    label_names = [id_to_label[str(i)] for i in sorted(int(k) for k in id_to_label)]

    X_train, y_train = load_processed_split(processed_dir / "train.npz")
    X_val, y_val = load_processed_split(processed_dir / "val.npz")
    X_test, y_test = load_processed_split(processed_dir / "test.npz")

    # 1. Logistic Regression (Baseline)
    lr_model, lr_meta = train_logistic_regression(X_train, y_train)
    save_model(lr_model, models_dir / "logistic_regression.joblib")
    lr_val = evaluate_multiclass(lr_model, X_val, y_val, id_to_label)

    # 2. Random Forest (Primary)
    rf_model, rf_meta = train_random_forest(X_train, y_train)
    save_model(rf_model, models_dir / "random_forest.joblib")
    rf_val = evaluate_multiclass(rf_model, X_val, y_val, id_to_label)

    # Select best supervised model on validation macro_f1
    selected_name = (
        "RandomForestClassifier"
        if rf_val["macro_f1"] >= lr_val["macro_f1"]
        else "LogisticRegression"
    )

    # Final single-pass test evaluation (no tuning after this)
    lr_test = evaluate_multiclass(lr_model, X_test, y_test, id_to_label)
    rf_test = evaluate_multiclass(rf_model, X_test, y_test, id_to_label)

    plot_confusion_matrix(
        lr_test["confusion_matrix"],
        label_names,
        "Logistic Regression — Test Confusion Matrix (Normalized)",
        fig_dir / "phase4_confusion_matrix_logistic_regression.png",
    )
    plot_confusion_matrix(
        rf_test["confusion_matrix"],
        label_names,
        "Random Forest — Test Confusion Matrix (Normalized)",
        fig_dir / "phase4_confusion_matrix_random_forest.png",
    )

    # 3. Isolation Forest (Unsupervised Anomaly Detector)
    if_model, if_meta = train_isolation_forest(
        X_train, y_train, benign_label_id=benign_id
    )
    save_model(if_model, models_dir / "isolation_forest.joblib")
    if_calib = calibrate_isolation_forest_threshold(
        if_model, X_val, y_val, benign_label_id=benign_id
    )
    if_val = evaluate_isolation_forest(
        if_model,
        X_val,
        y_val,
        threshold=if_calib["selected_threshold"],
        benign_label_id=benign_id,
    )
    if_test = evaluate_isolation_forest(
        if_model,
        X_test,
        y_test,
        threshold=if_calib["selected_threshold"],
        benign_label_id=benign_id,
    )
    plot_confusion_matrix(
        if_test["confusion_matrix"],
        ["Normal (BENIGN)", "Anomaly (Attack)"],
        "Isolation Forest — Test Binary Confusion Matrix",
        fig_dir / "phase4_isolation_forest_confusion_matrix.png",
        normalize=False,
    )

    comparison = {
        "supervised_models": {
            "LogisticRegression": {
                "training_meta": lr_meta,
                "validation": {
                    k: v
                    for k, v in lr_val.items()
                    if k not in ("confusion_matrix", "classification_report")
                },
                "test": {
                    k: v
                    for k, v in lr_test.items()
                    if k not in ("confusion_matrix", "classification_report")
                },
            },
            "RandomForestClassifier": {
                "training_meta": rf_meta,
                "validation": {
                    k: v
                    for k, v in rf_val.items()
                    if k not in ("confusion_matrix", "classification_report")
                },
                "test": {
                    k: v
                    for k, v in rf_test.items()
                    if k not in ("confusion_matrix", "classification_report")
                },
            },
        },
        "selected_supervised_model": selected_name,
        "unsupervised_anomaly_detector": {
            "IsolationForest": {
                "training_meta": if_meta,
                "validation_calibration": if_calib,
                "validation": if_val,
                "test": if_test,
            }
        },
    }
    (eval_dir / "phase4_model_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    reports = {
        "LogisticRegression_test": lr_test["classification_report"],
        "RandomForestClassifier_test": rf_test["classification_report"],
    }
    (eval_dir / "phase4_classification_reports.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )
    print("Phase 4 training and evaluation complete. Selected:", selected_name)


if __name__ == "__main__":
    main()
