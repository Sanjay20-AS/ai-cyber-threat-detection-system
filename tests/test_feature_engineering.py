"""Unit tests for src/feature_engineering.py."""

import numpy as np
import pandas as pd

from src.feature_engineering import investigate_features, select_features


def test_investigate_features_detects_leakage_duplicate_and_constant() -> None:
    df = pd.DataFrame(
        {
            "Flow ID": ["1", "2", "3"],
            "Fwd Header Length": [20, 40, 60],
            "Fwd Header Length.1": [20, 40, 60],
            "ConstCol": [0, 0, 0],
            "ValidCol": [1.0, 2.0, 3.0],
            "Label": ["BENIGN", "DDoS", "BENIGN"],
        }
    )
    report = investigate_features(df, target_col="Label")
    excluded = set(report["excluded_names"])
    assert "Flow ID" in excluded
    assert "Fwd Header Length.1" in excluded
    assert "ConstCol" in excluded
    assert "ValidCol" in report["retained_features"]


def test_select_features_prevents_target_leakage() -> None:
    df = pd.DataFrame(
        {
            "f1": [1, 2, 3],
            "drop_me": [0, 0, 0],
            "Label": ["BENIGN", "DDoS", "BENIGN"],
        }
    )
    X, y = select_features(df, excluded_features=["drop_me"], target_col="Label")
    assert list(X.columns) == ["f1"]
    assert "Label" not in X.columns
    assert y.tolist() == ["BENIGN", "DDoS", "BENIGN"]
