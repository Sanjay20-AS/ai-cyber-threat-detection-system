"""End-to-end Phase 3 preprocessing runner for CIC-IDS2017."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import discover_csv_files, read_csv_safe
from src.feature_engineering import investigate_features, select_features
from src.preprocessing import (
    build_label_mapping,
    build_preprocessing_pipeline,
    encode_target,
    normalize_labels,
    replace_inf_with_nan,
    save_label_mapping,
    save_pipeline,
    stratified_split,
)


def _split_class_stats(y_split: pd.Series, id_to_label: dict[str, str]) -> dict[str, Any]:
    counts = y_split.value_counts().to_dict()
    total = len(y_split)
    return {
        id_to_label[str(int(k))]: {
            "count": int(v),
            "percentage": round(int(v) / total * 100.0, 4) if total > 0 else 0.0,
        }
        for k, v in sorted(counts.items(), key=lambda item: -item[1])
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw" / "CIC-IDS2017"
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    eval_dir = project_root / "reports" / "evaluation"

    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    csv_files = discover_csv_files(raw_dir)
    frames: list[pd.DataFrame] = []
    total_inf_replaced = 0

    for path in csv_files:
        df_file = read_csv_safe(path, strip_columns=True)
        assert isinstance(df_file, pd.DataFrame)
        df_file["Label"] = normalize_labels(df_file["Label"])
        df_file, inf_cnt = replace_inf_with_nan(df_file)
        total_inf_replaced += inf_cnt

        num_cols = df_file.select_dtypes(include=[np.number]).columns
        df_file[num_cols] = df_file[num_cols].astype(np.float32)
        frames.append(df_file)

    full_df = pd.concat(frames, ignore_index=True)
    del frames

    missing_before = int(full_df.isna().sum().sum())

    # Investigate features on full dataset
    feat_report = investigate_features(full_df, target_col="Label", corr_threshold=0.95)
    excluded = feat_report["excluded_names"]

    X, y_raw = select_features(full_df, excluded_features=excluded, target_col="Label")
    del full_df

    mapping = build_label_mapping(y_raw)
    save_label_mapping(mapping, models_dir / "label_mapping.json")
    y = encode_target(y_raw, mapping["label_to_id"])

    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        X, y, train_size=0.70, val_size=0.15, test_size=0.15, random_state=42
    )
    del X, y

    numeric_features = list(X_train.columns)
    pipeline = build_preprocessing_pipeline(
        numeric_features=numeric_features,
        categorical_features=None,
        scale_numeric=True,
    )
    pipeline.fit(X_train)
    save_pipeline(pipeline, models_dir / "preprocessing_pipeline.joblib")

    X_train_proc = pipeline.transform(X_train).astype(np.float32)
    X_val_proc = pipeline.transform(X_val).astype(np.float32)
    X_test_proc = pipeline.transform(X_test).astype(np.float32)

    missing_after_train = int(np.isnan(X_train_proc).sum())
    missing_after_val = int(np.isnan(X_val_proc).sum())
    missing_after_test = int(np.isnan(X_test_proc).sum())

    np.savez_compressed(
        processed_dir / "train.npz",
        X=X_train_proc,
        y=y_train.to_numpy(dtype=np.int64),
    )
    np.savez_compressed(
        processed_dir / "val.npz",
        X=X_val_proc,
        y=y_val.to_numpy(dtype=np.int64),
    )
    np.savez_compressed(
        processed_dir / "test.npz",
        X=X_test_proc,
        y=y_test.to_numpy(dtype=np.int64),
    )

    report = {
        "total_files": len(csv_files),
        "total_rows": int(len(y_train) + len(y_val) + len(y_test)),
        "total_inf_replaced": total_inf_replaced,
        "missing_before_imputation": missing_before,
        "missing_after_imputation": {
            "train": missing_after_train,
            "val": missing_after_val,
            "test": missing_after_test,
        },
        "feature_investigation": {
            "total_input_features": feat_report["total_input_features"],
            "excluded_features": feat_report["excluded_features"],
            "retained_feature_count": len(numeric_features),
            "retained_features": numeric_features,
            "high_correlation_pair_count": len(feat_report["high_correlation_pairs"]),
        },
        "splits": {
            "train": {
                "rows": int(len(y_train)),
                "features": int(X_train_proc.shape[1]),
                "classes": _split_class_stats(y_train, mapping["id_to_label"]),
            },
            "val": {
                "rows": int(len(y_val)),
                "features": int(X_val_proc.shape[1]),
                "classes": _split_class_stats(y_val, mapping["id_to_label"]),
            },
            "test": {
                "rows": int(len(y_test)),
                "features": int(X_test_proc.shape[1]),
                "classes": _split_class_stats(y_test, mapping["id_to_label"]),
            },
        },
    }

    report_path = eval_dir / "phase3_preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Phase 3 preprocessing complete.")
    print("Report saved to:", report_path)


if __name__ == "__main__":
    main()
