"""Unit tests for src/preprocessing.py using small synthetic fixtures."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    build_label_mapping,
    build_preprocessing_pipeline,
    decode_target,
    detect_empty_and_constant_columns,
    encode_target,
    load_label_mapping,
    load_pipeline,
    normalize_column_names,
    normalize_labels,
    replace_inf_with_nan,
    save_label_mapping,
    save_pipeline,
    stratified_split,
    validate_schema,
)


def test_normalize_column_names_and_duplicates() -> None:
    cols, dups = normalize_column_names([" A ", "B", "A ", " Label"])
    assert cols == ["A", "B", "A", "Label"]
    assert dups == ["A"]


def test_normalize_labels_preserves_meaning() -> None:
    s = pd.Series([" BENIGN ", "DDoS", " Web Attack  XSS "])
    norm = normalize_labels(s)
    assert norm.tolist() == ["BENIGN", "DDoS", "Web Attack  XSS"]


def test_validate_schema_raises_without_target() -> None:
    df = pd.DataFrame({"A": [1, 2]})
    with pytest.raises(ValueError, match="Target column"):
        validate_schema(df, target_col="Label")


def test_replace_inf_with_nan() -> None:
    df = pd.DataFrame({"A": [1.0, np.inf, -np.inf, 2.0], "Label": ["a", "b", "c", "d"]})
    cleaned, count = replace_inf_with_nan(df)
    assert count == 2
    assert cleaned["A"].isna().sum() == 2


def test_detect_empty_and_constant_columns() -> None:
    df = pd.DataFrame(
        {
            "empty": [np.nan, np.nan, np.nan],
            "const": [5, 5, 5],
            "varying": [1, 2, 3],
            "Label": ["A", "B", "A"],
        }
    )
    res = detect_empty_and_constant_columns(df, exclude_cols=["Label"])
    assert res["empty_columns"] == ["empty"]
    assert res["constant_columns"] == ["const"]


def test_target_encoding_decoding_and_persistence(tmp_path: Path) -> None:
    labels = pd.Series([" BENIGN ", "DDoS", "PortScan", "BENIGN"])
    mapping = build_label_mapping(labels)
    encoded = encode_target(labels, mapping["label_to_id"])
    decoded = decode_target(encoded, mapping["id_to_label"])
    assert decoded == ["BENIGN", "DDoS", "PortScan", "BENIGN"]

    saved = save_label_mapping(mapping, tmp_path / "label_mapping.json")
    loaded = load_label_mapping(saved)
    assert loaded == mapping


def test_stratified_split_reproducibility_and_integrity() -> None:
    n = 100
    X = pd.DataFrame({"f1": np.arange(n, dtype=float), "f2": np.arange(n, dtype=float) * 2})
    y = pd.Series(["BENIGN"] * 80 + ["DDoS"] * 20)

    X_tr, X_val, X_te, y_tr, y_val, y_te = stratified_split(
        X, y, train_size=0.70, val_size=0.15, test_size=0.15, random_state=42
    )
    assert len(X_tr) == 70
    assert len(X_val) == 15
    assert len(X_te) == 15
    assert (y_tr == "DDoS").sum() == 14
    assert (y_val == "DDoS").sum() == 3
    assert (y_te == "DDoS").sum() == 3


def test_pipeline_train_only_fit_unseen_category_and_persistence(tmp_path: Path) -> None:
    X_train = pd.DataFrame({"num": [1.0, 2.0, np.nan, 4.0], "cat": ["a", "b", "a", "b"]})
    X_test = pd.DataFrame({"num": [10.0, np.nan], "cat": ["unseen_cat", "a"]})

    pipe = build_preprocessing_pipeline(["num"], ["cat"], scale_numeric=True)
    pipe.fit(X_train)
    out_test = pipe.transform(X_test)
    assert out_test.shape[0] == 2
    assert not np.isnan(out_test).any()

    saved = save_pipeline(pipe, tmp_path / "pipe.joblib")
    loaded = load_pipeline(saved)
    np.testing.assert_allclose(loaded.transform(X_test), out_test)
