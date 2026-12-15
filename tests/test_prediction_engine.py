"""Unit tests for src/prediction_engine.py using temporary synthetic artifacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.prediction_engine import PredictionEngine


@pytest.fixture()
def engine_artifacts(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.RandomState(42)
    cols = ["f1", "f2", "f3"]
    X_raw = pd.DataFrame(rng.randn(30, 3), columns=cols)
    y = np.array([0] * 20 + [1] * 10, dtype=np.int64)

    pipe = ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    X_proc = pipe.fit_transform(X_raw)

    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(X_proc, y)

    iso = IsolationForest(n_estimators=10, random_state=42)
    iso.fit(X_proc[:20])

    pipe_path = tmp_path / "pipe.joblib"
    rf_path = tmp_path / "rf.joblib"
    iso_path = tmp_path / "iso.joblib"
    map_path = tmp_path / "label_mapping.json"

    joblib.dump(pipe, pipe_path)
    joblib.dump(rf, rf_path)
    joblib.dump(iso, iso_path)
    map_path.write_text(
        json.dumps(
            {
                "label_to_id": {"BENIGN": 0, "DDoS": 1},
                "id_to_label": {"0": "BENIGN", "1": "DDoS"},
            }
        ),
        encoding="utf-8",
    )
    return {
        "pipe": pipe_path,
        "rf": rf_path,
        "iso": iso_path,
        "map": map_path,
    }


def test_missing_artifact_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PredictionEngine(pipeline_path=tmp_path / "missing.joblib")


def test_single_and_batch_prediction_serialization(engine_artifacts: dict[str, Path]) -> None:
    engine = PredictionEngine(
        pipeline_path=engine_artifacts["pipe"],
        model_path=engine_artifacts["rf"],
        label_mapping_path=engine_artifacts["map"],
        isolation_forest_path=engine_artifacts["iso"],
        isolation_threshold=0.0,
    )

    single = engine.predict({"f1": 0.1, "f2": -0.2, "f3": 0.3})
    assert len(single) == 1
    res = single[0]
    assert res["predicted_label"] in {"BENIGN", "DDoS"}
    assert 0.0 <= res["predicted_class_confidence"] <= 1.0
    assert abs(sum(res["class_probabilities"].values()) - 1.0) < 1e-4
    assert "novelty_signal" in res
    assert isinstance(res["novelty_signal"]["is_anomaly"], bool)
    json.dumps(res)  # Must be JSON-serializable

    batch = engine.predict(
        [
            {"f1": 0.1, "f2": -0.2, "f3": 0.3},
            {"f1": 1.5, "f2": 0.5, "f3": -0.5},
        ]
    )
    assert len(batch) == 2


def test_input_validation_errors(engine_artifacts: dict[str, Path]) -> None:
    engine = PredictionEngine(
        pipeline_path=engine_artifacts["pipe"],
        model_path=engine_artifacts["rf"],
        label_mapping_path=engine_artifacts["map"],
        isolation_forest_path=None,
    )

    # Missing feature
    with pytest.raises(ValueError, match="Feature schema mismatch"):
        engine.predict({"f1": 0.1, "f2": 0.2})

    # Wrong order DataFrame
    with pytest.raises(ValueError, match="exact expected order"):
        engine.predict(pd.DataFrame([{"f2": 0.1, "f1": 0.2, "f3": 0.3}]))

    # NaN / Inf
    with pytest.raises(ValueError, match="NaN"):
        engine.predict({"f1": float("nan"), "f2": 0.2, "f3": 0.3})
    with pytest.raises(ValueError, match="infinite"):
        engine.predict({"f1": float("inf"), "f2": 0.2, "f3": 0.3})

    # Non-numeric
    with pytest.raises(ValueError, match="non-numeric"):
        engine.predict({"f1": "abc", "f2": 0.2, "f3": 0.3})

    # Invalid type
    with pytest.raises(TypeError):
        engine.predict("invalid")  # type: ignore[arg-type]
