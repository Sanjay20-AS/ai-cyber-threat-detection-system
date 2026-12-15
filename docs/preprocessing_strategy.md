# Phase 3: Preprocessing and Feature Engineering Strategy

## 1. Data-Quality Issues & Handling

- **Column & Label Normalization:** Leading/trailing whitespace is stripped from all 79 column headers and `Label` values in memory without modifying raw CSVs.
- **Infinite Values:** `4,376` `+inf` / `-inf` values (in `Flow Bytes/s` and `Flow Packets/s`) were replaced with `NaN` prior to imputation.
- **Missing Values:** `1,358` original `NaN` values + `4,376` converted `inf` values = `5,734` total missing values before imputation. After median imputation (fitted on `train` only), `0` missing values remain in `train`, `val`, and `test`.
- **Duplicate Records:** Not automatically deleted in Phase 3; documented for awareness.

## 2. Feature Inclusion and Exclusion Decisions

Out of **78** input features (excluding `Label`), **9** were excluded and **69** were retained:

| Feature | Reason for Exclusion | Leakage Risk | Unsuitable for Inference |
|---|---|---|---|
| `Fwd Header Length.1` | Duplicate header artifact of `Fwd Header Length` in CIC-IDS2017 CSVs | No | Yes |
| `Bwd PSH Flags` | Zero-variance (constant) column | No | Yes |
| `Bwd URG Flags` | Zero-variance (constant) column | No | Yes |
| `Fwd Avg Bytes/Bulk` | Zero-variance (constant) column | No | Yes |
| `Fwd Avg Packets/Bulk` | Zero-variance (constant) column | No | Yes |
| `Fwd Avg Bulk Rate` | Zero-variance (constant) column | No | Yes |
| `Bwd Avg Bytes/Bulk` | Zero-variance (constant) column | No | Yes |
| `Bwd Avg Packets/Bulk` | Zero-variance (constant) column | No | Yes |
| `Bwd Avg Bulk Rate` | Zero-variance (constant) column | No | Yes |

- **Identifiers/Timestamps:** `Flow ID`, `Source IP`, `Destination IP`, and `Timestamp` are not present in these 8 ISCX CSVs.
- **High Correlation:** `38` numeric feature pairs with `|r| >= 0.95` were detected and logged; not blindly dropped so tree-based models (Random Forest) and linear models (Logistic Regression) can be compared fairly in Phase 4.

## 3. Leakage Prevention

- `Label` is separated before any transformation and never included in `X`.
- `ColumnTransformer` (`SimpleImputer(strategy="median")` + `StandardScaler()`) is fitted **strictly on `X_train`** (`1,981,520` rows) and applied via `.transform()` to `X_val` and `X_test`.

## 4. Train / Validation / Test Splitting Strategy

- **Strategy:** Stratified random split (**70% train / 15% val / 15% test**, `random_state=42`).
  - `train`: `1,981,520` rows × `69` features
  - `val`: `424,611` rows × `69` features
  - `test`: `424,612` rows × `69` features
- **Justification:** In CIC-IDS2017, most attack classes (e.g., `DDoS`, `PortScan`, `Heartbleed`, `Infiltration`, `Web Attack`) appear in only a single day/file. A file-based split would leave several classes completely absent from training or testing. Stratified splitting preserves all **15** classes (including `Heartbleed` with 11 total rows) across all splits.
- **Limitation:** Stratified random splitting across all days may allow temporally adjacent/correlated flows from the same capture window to appear in both train and test.

## 5. Class Imbalance

- Severe imbalance (`BENIGN` = 80.30%, `Heartbleed` = 0.0004%) is preserved without SMOTE or oversampling before splitting. Class-weighting (`class_weight="balanced"`) will be evaluated in Phase 4.

## 6. Processed Formats & Reproducibility

- **Processed Splits:** `data/processed/train.npz`, `val.npz`, `test.npz` (compressed NumPy `.npz`, `float32` features, `int64` labels).
- **Artifacts:** `models/preprocessing_pipeline.joblib` and `models/label_mapping.json`.
- **Reproducibility:** Fixed `random_state=42` for splitting.
