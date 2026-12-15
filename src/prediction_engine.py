"""Reusable prediction engine for single-flow and batch network traffic inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.risk_scoring import score_flow_risk

DEFAULT_ISOLATION_THRESHOLD = 0.031841


class PredictionEngine:
    """Loads Phase 3/4 artifacts once and performs validated, JSON-serializable inference."""

    def __init__(
        self,
        pipeline_path: str | Path = "models/preprocessing_pipeline.joblib",
        model_path: str | Path = "models/random_forest.joblib",
        label_mapping_path: str | Path = "models/label_mapping.json",
        isolation_forest_path: str | Path | None = "models/isolation_forest.joblib",
        isolation_threshold: float = DEFAULT_ISOLATION_THRESHOLD,
    ) -> None:
        self.pipeline = self._load_joblib(pipeline_path, "preprocessing pipeline")
        self.model = self._load_joblib(model_path, "Random Forest model")

        mapping_file = Path(label_mapping_path)
        if not mapping_file.exists():
            raise FileNotFoundError(f"Label mapping not found: {mapping_file}")
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        self.id_to_label: dict[str, str] = mapping["id_to_label"]
        self.label_to_id: dict[str, int] = mapping["label_to_id"]

        self.expected_features: list[str] = list(self.pipeline.feature_names_in_)
        self.expected_feature_count: int = int(self.pipeline.n_features_in_)

        self.isolation_forest: Any | None = None
        self.isolation_threshold: float = float(isolation_threshold)
        if isolation_forest_path is not None and Path(isolation_forest_path).exists():
            self.isolation_forest = self._load_joblib(
                isolation_forest_path, "Isolation Forest model"
            )

    @staticmethod
    def _load_joblib(path: str | Path, description: str) -> Any:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Required {description} not found: {file_path}")
        return joblib.load(file_path)

    def _validate_and_to_dataframe(
        self, flows: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame
    ) -> pd.DataFrame:
        if isinstance(flows, dict):
            df = pd.DataFrame([flows])
        elif isinstance(flows, list):
            if len(flows) == 0:
                raise ValueError("Input flow list cannot be empty.")
            df = pd.DataFrame(flows)
        elif isinstance(flows, pd.DataFrame):
            if flows.empty:
                raise ValueError("Input DataFrame cannot be empty.")
            df = flows.copy()
        else:
            raise TypeError(
                f"Expected dict, list[dict], or DataFrame; got {type(flows).__name__}"
            )

        actual_cols = list(df.columns)
        missing = [c for c in self.expected_features if c not in actual_cols]
        extra = [c for c in actual_cols if c not in self.expected_features]
        if missing or extra:
            raise ValueError(
                f"Feature schema mismatch. Missing: {missing[:5]} (total {len(missing)}), "
                f"Extra: {extra[:5]} (total {len(extra)})."
            )
        if actual_cols != self.expected_features:
            raise ValueError(
                "Feature columns are not in the exact expected order."
            )

        # Reject non-numeric, NaN, or infinite values
        for col in self.expected_features:
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    df[col] = pd.to_numeric(df[col], errors="raise")
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Feature '{col}' contains non-numeric values."
                    ) from exc

        arr = df.to_numpy(dtype=np.float64)
        if np.isnan(arr).any():
            raise ValueError("Input contains NaN values.")
        if np.isinf(arr).any():
            raise ValueError("Input contains infinite (inf/-inf) values.")

        return df

    def predict(
        self, flows: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame
    ) -> list[dict[str, Any]]:
        """Run validated preprocessing, classification, risk scoring, and optional novelty detection."""
        df = self._validate_and_to_dataframe(flows)
        X_transformed = self.pipeline.transform(df)

        proba_matrix = self.model.predict_proba(X_transformed)
        pred_ids = self.model.predict(X_transformed)
        model_classes = [int(c) for c in self.model.classes_]

        iso_scores: np.ndarray | None = None
        if self.isolation_forest is not None:
            iso_scores = self.isolation_forest.decision_function(X_transformed)

        results: list[dict[str, Any]] = []
        for idx in range(len(df)):
            class_id = int(pred_ids[idx])
            pred_label = self.id_to_label[str(class_id)]
            probs = proba_matrix[idx]

            class_probs = {
                self.id_to_label[str(cid)]: round(float(p), 6)
                for cid, p in zip(model_classes, probs)
            }
            confidence = round(float(probs[model_classes.index(class_id)]), 6)
            risk_info = score_flow_risk(class_probs, benign_label="BENIGN")

            entry: dict[str, Any] = {
                "predicted_label": pred_label,
                "predicted_class_id": class_id,
                "predicted_class_confidence": confidence,
                "class_probabilities": class_probs,
                "benign_probability": risk_info["benign_probability"],
                "risk_score": risk_info["risk_score"],
                "severity": risk_info["severity"],
                "risk_note": risk_info["risk_note"],
            }

            if iso_scores is not None:
                score_val = round(float(iso_scores[idx]), 6)
                entry["novelty_signal"] = {
                    "anomaly_score": score_val,
                    "threshold": self.isolation_threshold,
                    "is_anomaly": bool(score_val < self.isolation_threshold),
                    "note": (
                        "Separate unsupervised novelty signal (score < threshold); "
                        "not confirmation of malicious activity."
                    ),
                }

            results.append(entry)

        return results
