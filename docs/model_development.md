# Phase 4: AI Model Development and Evaluation

## 1. Overview & Objectives

Phase 4 develops, evaluates, compares, and persists three models on the preprocessed CIC-IDS2017 dataset (`1,981,520` train / `424,611` val / `424,612` test; `69` features; `15` classes):
1. **Logistic Regression** — Supervised multiclass baseline.
2. **Random Forest** — Primary supervised multiclass classifier.
3. **Isolation Forest** — Unsupervised benign-only anomaly detector.

## 2. Training Configurations & Imbalance Handling

| Model | Configuration | Imbalance Strategy | Training Time (s) |
|---|---|---|---:|
| **Logistic Regression** | `solver="lbfgs"`, `max_iter=200`, `random_state=42` | `class_weight="balanced"` | 756.76 |
| **Random Forest** | `n_estimators=100`, `max_depth=25`, `min_samples_leaf=2`, `n_jobs=-1`, `random_state=42` | `class_weight="balanced_subsample"` | 754.75 |
| **Isolation Forest** | `n_estimators=100`, `contamination="auto"`, `n_jobs=-1`, `random_state=42` | Benign-only novelty detection (`200,000` sampled benign train rows) | 0.84 |

- **Logistic Regression Convergence Note:** `lbfgs` reached `max_iter=200` with a `ConvergenceWarning`, which is expected on 1.98M rows with severe class imbalance and `class_weight="balanced"`.

## 3. Supervised Multiclass Results

### Validation Split (`424,611` rows)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.817614 | 0.331291 | 0.855418 | 0.395890 | 0.871631 |
| **Random Forest** | **0.996270** | **0.859721** | **0.885170** | **0.849829** | **0.997179** |

**Selected Supervised Model:** `RandomForestClassifier` (selected on validation `macro_f1 = 0.849829` vs `0.395890`, alongside `weighted_f1 = 0.997179`).

### Final Test Split (`424,612` rows — evaluated once, no post-test tuning)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.817591 | 0.325252 | 0.872254 | 0.386658 | 0.871575 |
| **Random Forest** | **0.996222** | **0.891745** | **0.906982** | **0.869207** | **0.997123** |

## 4. Unsupervised Anomaly Detection (Isolation Forest)

- **Strategy:** Fitted on `200,000` deterministically sampled `BENIGN` training rows (`random_state=42`). Isolation Forest outputs binary **Normal vs. Anomaly** decisions; it does **not** identify specific attack families.
- **Threshold Calibration (Validation Only):** Evaluated candidate percentiles of benign validation `decision_function` scores (`1.0, 2.5, 5.0, 10.0, 15.0, 20.0`). Selected the **10th percentile** (`threshold = 0.031841`), maximizing validation binary F1 (`0.487543`).
- **Final Test Results:**
  - Accuracy: `0.812118`
  - Binary Precision: `0.526892` | Binary Recall: `0.453238` | Binary F1: `0.487298`
  - False Positive Rate: `0.099840` | False Negative Rate: `0.546762`
  - Confusion Matrix (`[Normal, Anomaly]`): `[[306923, 34042], [45735, 37912]]`

## 5. Limitations

- **Heartbleed Low Support:** `Heartbleed` has only **11** total samples (`8` train, `2` val, `1` test). Although Random Forest scored `1.0` F1 on the single test sample (and Logistic Regression `0.20` F1), **1 test sample cannot support reliable generalization claims**.
- **Stratified Random Split:** Because CIC-IDS2017 attack classes often appear in single capture days, a stratified random split was used; this does not prove generalization to unseen days or external networks.

## 6. Reproduction Commands

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m src.run_training
```
