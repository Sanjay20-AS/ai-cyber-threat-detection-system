"""Reusable data preprocessing, splitting, and pipeline utilities for Phase 3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def normalize_column_names(
    columns: list[str],
) -> tuple[list[str], list[str]]:
    """Strip whitespace from column names and detect duplicates.

    Returns:
        Tuple of (normalized_columns, duplicate_column_names).
    """
    normalized = [str(c).strip() for c in columns]
    seen: set[str] = set()
    duplicates: list[str] = []
    for col in normalized:
        if col in seen and col not in duplicates:
            duplicates.append(col)
        seen.add(col)
    return normalized, duplicates


def normalize_labels(series: pd.Series) -> pd.Series:
    """Strip leading/trailing whitespace from target labels without merging classes."""
    return series.astype(str).str.strip()


def validate_schema(
    df: pd.DataFrame,
    expected_columns: list[str] | None = None,
    target_col: str = "Label",
) -> dict[str, Any]:
    """Validate that target column exists and check for missing/unexpected columns."""
    cols = list(df.columns)
    if target_col not in cols:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    missing_cols: list[str] = []
    unexpected_cols: list[str] = []
    if expected_columns is not None:
        expected_set = set(expected_columns)
        actual_set = set(cols)
        missing_cols = sorted(expected_set - actual_set)
        unexpected_cols = sorted(actual_set - expected_set)

    return {
        "target_present": True,
        "missing_columns": missing_cols,
        "unexpected_columns": unexpected_cols,
    }


def replace_inf_with_nan(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Replace +inf and -inf with NaN in numeric columns.

    Returns:
        Tuple of (updated_df, total_inf_replaced).
    """
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    inf_count = 0
    for col in num_cols:
        arr = out[col].to_numpy()
        mask = np.isinf(arr)
        cnt = int(mask.sum())
        if cnt > 0:
            inf_count += cnt
            out.loc[mask, col] = np.nan
    return out, inf_count


def detect_empty_and_constant_columns(
    df: pd.DataFrame,
    exclude_cols: list[str] | None = None,
) -> dict[str, list[str]]:
    """Identify all-NaN (empty) and zero-variance (constant) columns."""
    exclude = set(exclude_cols or [])
    empty_cols: list[str] = []
    constant_cols: list[str] = []

    for col in df.columns:
        if col in exclude:
            continue
        series = df[col]
        non_null = series.dropna()
        if len(non_null) == 0:
            empty_cols.append(str(col))
        elif non_null.nunique() <= 1:
            constant_cols.append(str(col))

    return {"empty_columns": empty_cols, "constant_columns": constant_cols}


def build_label_mapping(labels: pd.Series) -> dict[str, Any]:
    """Build a reproducible sorted mapping between string labels and integer IDs."""
    unique_labels = sorted(normalize_labels(labels).unique().tolist())
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
    id_to_label = {str(idx): label for label, idx in label_to_id.items()}
    return {"label_to_id": label_to_id, "id_to_label": id_to_label}


def encode_target(labels: pd.Series, label_to_id: dict[str, int]) -> pd.Series:
    """Encode string target labels to integers using ``label_to_id``."""
    norm = normalize_labels(labels)
    unknown = set(norm.unique()) - set(label_to_id.keys())
    if unknown:
        raise ValueError(f"Unknown target labels encountered: {sorted(unknown)}")
    return norm.map(label_to_id).astype(np.int64)


def decode_target(encoded: pd.Series | np.ndarray, id_to_label: dict[str, str]) -> list[str]:
    """Decode integer target IDs back to human-readable class names."""
    return [id_to_label[str(int(val))] for val in encoded]


def save_label_mapping(mapping: dict[str, Any], path: str | Path) -> Path:
    """Save label mapping dictionary to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return out_path


def load_label_mapping(path: str | Path) -> dict[str, Any]:
    """Load label mapping dictionary from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split features and target into stratified train, validation, and test sets."""
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=train_size, stratify=y, random_state=random_state
    )
    relative_val = val_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=relative_val,
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessing_pipeline(
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric and categorical features."""
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", Pipeline(steps=num_steps), numeric_features)
    ]

    if categorical_features:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore", sparse_output=False
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def save_pipeline(pipeline: ColumnTransformer, path: str | Path) -> Path:
    """Persist a fitted preprocessing pipeline using joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_path)
    return out_path


def load_pipeline(path: str | Path) -> ColumnTransformer:
    """Load a persisted preprocessing pipeline using joblib."""
    return joblib.load(Path(path))
