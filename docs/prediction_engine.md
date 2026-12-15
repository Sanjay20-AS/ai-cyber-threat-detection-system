# Phase 5: Prediction Engine and Risk Scoring

## 1. Architecture and Inference Flow

1. **Artifact Loading (`PredictionEngine.__init__`):** Loads `models/preprocessing_pipeline.joblib`, `models/random_forest.joblib`, `models/label_mapping.json`, and optionally `models/isolation_forest.joblib` (with calibrated threshold `0.031841`) once at initialization.
2. **Input Validation (`_validate_and_to_dataframe`):** Accepts a single flow (`dict`), a batch (`list[dict]`), or a `pd.DataFrame`. Enforces exact 69-feature schema and column order (`pipeline.feature_names_in_`), rejecting missing, extra, out-of-order, non-numeric, `NaN`, or `inf`/`-inf` values.
3. **Single-Pass Preprocessing:** Applies `pipeline.transform(df)` **exactly once** (median imputation + standard scaling fitted on Phase 3 training data).
4. **Supervised Classification & Risk Scoring:** Runs `RandomForestClassifier.predict` and `predict_proba`, maps class IDs to human-readable labels via `label_mapping.json`, and computes the model-derived risk score and severity band.
5. **Separate Novelty Signal:** Optionally runs `IsolationForest.decision_function(X_transformed)` and compares against `0.031841` (`score < threshold`).

## 2. Risk-Score Formula and Severity Thresholds

$$\text{risk\_score} = \text{clamp}\big(100 \times (1 - P(\text{BENIGN})),\; 0,\; 100\big)$$

- `P(BENIGN)` is looked up by class name (`"BENIGN"`) in `class_probabilities`, never by an assumed index.
- **Severity Bands (`src/risk_scoring.py`):**
  - `0–24`: **Low**
  - `25–49`: **Medium**
  - `50–74`: **High**
  - `75–100`: **Critical**

## 3. Interpreting Output Fields

- **`predicted_class_confidence`:** Probability of the highest-scoring predicted class.
- **`benign_probability`:** Predicted probability of `BENIGN`.
- **`risk_score`:** Uncalibrated model-derived risk indicator (`0–100`), **not** a verified attack probability.
- **`novelty_signal`:** Separate unsupervised Isolation Forest `anomaly_score` and `is_anomaly` flag (`score < 0.031841`); **not** combined with `risk_score` and **not** confirmation of malicious activity.

## 4. Running the Demonstration

```powershell
.\.venv\Scripts\python.exe -m src.run_prediction
```

## 5. Limitations

- Probabilities from `RandomForestClassifier` are uncalibrated.
- Rare classes (e.g., `Heartbleed` with 1 test sample) have unreliable confidence estimates.
- Not validated on live production network traffic; predictions must be investigated by an analyst rather than treated as confirmed attacks.
