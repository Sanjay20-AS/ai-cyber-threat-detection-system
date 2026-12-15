"""Feature investigation and selection utilities for CIC-IDS2017."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing import detect_empty_and_constant_columns

LEAKAGE_CANDIDATE_NAMES = {
    "flow id",
    "source ip",
    "src ip",
    "destination ip",
    "dst ip",
    "timestamp",
}


def investigate_features(
    df: pd.DataFrame,
    target_col: str = "Label",
    corr_threshold: float = 0.95,
) -> dict[str, Any]:
    """Inspect features for leakage candidates, duplicate headers, constants, and high correlation."""
    feature_cols = [c for c in df.columns if c != target_col]

    leakage_cols = [
        c for c in feature_cols if c.strip().lower() in LEAKAGE_CANDIDATE_NAMES
    ]
    duplicate_header_cols = [
        c
        for c in feature_cols
        if c.endswith(".1") and c[:-2] in feature_cols
    ]

    quality = detect_empty_and_constant_columns(df, exclude_cols=[target_col])

    exclusions: list[dict[str, Any]] = []
    for col in leakage_cols:
        exclusions.append(
            {
                "feature": col,
                "reason": "Identifier/timestamp field that may introduce target or temporal leakage.",
                "leakage_risk": True,
                "unsuitable_for_inference": True,
            }
        )
    for col in duplicate_header_cols:
        exclusions.append(
            {
                "feature": col,
                "reason": f"Duplicate header artifact of '{col[:-2]}' in CIC-IDS2017 CSVs.",
                "leakage_risk": False,
                "unsuitable_for_inference": True,
            }
        )
    for col in quality["empty_columns"]:
        exclusions.append(
            {
                "feature": col,
                "reason": "All-empty (100% NaN) column with no predictive signal.",
                "leakage_risk": False,
                "unsuitable_for_inference": True,
            }
        )
    for col in quality["constant_columns"]:
        exclusions.append(
            {
                "feature": col,
                "reason": "Zero-variance (constant) column with no predictive signal.",
                "leakage_risk": False,
                "unsuitable_for_inference": True,
            }
        )

    # Check high-correlation pairs on numeric features (excluding already-excluded)
    excluded_set = {e["feature"] for e in exclusions}
    numeric_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c != target_col and c not in excluded_set
    ]
    high_corr_pairs: list[dict[str, Any]] = []
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        for col in upper.columns:
            for row in upper.index:
                val = upper.loc[row, col]
                if pd.notna(val) and float(val) >= corr_threshold:
                    high_corr_pairs.append(
                        {
                            "feature_1": str(row),
                            "feature_2": str(col),
                            "abs_correlation": round(float(val), 4),
                        }
                    )

    return {
        "total_input_features": len(feature_cols),
        "excluded_features": exclusions,
        "excluded_names": sorted(excluded_set),
        "retained_features": [c for c in feature_cols if c not in excluded_set],
        "high_correlation_pairs": high_corr_pairs,
    }


def select_features(
    df: pd.DataFrame,
    excluded_features: list[str],
    target_col: str = "Label",
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features X and target y, ensuring target_col is never in X."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    drop_cols = set(excluded_features) | {target_col}
    keep_cols = [c for c in df.columns if c not in drop_cols]
    X = df[keep_cols].copy()
    y = df[target_col].copy()
    return X, y
