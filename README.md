# AI-Powered Cybersecurity Threat Detection System

> **Status:** Phases 1–9 Complete — Local End-to-End Simulation, ML Inference, SQLite Alert Management, and Streamlit SOC Dashboard

## 1. Project Overview

The **AI-Powered Cybersecurity Threat Detection System** is a defensive, locally simulated Security Operations Center (SOC) platform developed using Python, Scikit-learn, SQLite, and Streamlit.

The project demonstrates an end-to-end machine learning-based network intrusion detection workflow using the **CIC-IDS2017 benchmark dataset**.

It covers the complete lifecycle of a cybersecurity threat detection pipeline:

- Network traffic dataset ingestion and exploratory data analysis.
- Data cleaning, preprocessing, and feature engineering.
- Supervised and unsupervised machine learning.
- Multiclass intrusion classification and risk scoring.
- Reproducible virtual network traffic simulation.
- Automated alert generation and SQLite storage.
- Interactive SOC monitoring and analyst investigation.

The system is designed as a local educational and portfolio project. It does not perform live network monitoring, packet capture, or external network scanning.

## 2. Project Architecture

```text
                 CIC-IDS2017 DATASET
                  8 CSV Files
                  2.83M Rows
                        |
                        v
              DATA LOADING & EDA
                  Phase 2
                        |
                        v
             PREPROCESSING & FEATURE
                  ENGINEERING
                  Phase 3
             78 Input Features
               69 Retained
                        |
                        v
                MODEL TRAINING
                  Phase 4
             +--------------------+
             | Logistic Regression|
             | Random Forest      |
             | Isolation Forest   |
             +--------------------+
                        |
                        v
              PREDICTION ENGINE
               & RISK SCORING
                  Phase 5
                        |
                        v
             VIRTUAL TRAFFIC
                 SIMULATION
                  Phase 6
                        |
                        v
                JSONL EVENTS
                        |
                        v
             ALERT MANAGEMENT
                & SQLITE DB
                  Phase 7
                        |
                        v
               STREAMLIT SOC
                 DASHBOARD
                  Phase 8
                        |
                        v
              ANALYST INVESTIGATION
              STATUS & NOTES UPDATES
```

### Main Components

| Component | Description |
|---|---|
| Data Pipeline | Loads and analyzes CIC-IDS2017 network-flow data. |
| Preprocessing | Handles missing values, infinities, feature selection, scaling, and data splitting. |
| ML Models | Trains and evaluates Logistic Regression, Random Forest, and Isolation Forest. |
| Prediction Engine | Produces predicted traffic classes and class probabilities. |
| Risk Scoring | Calculates model-derived risk scores and severity levels. |
| Traffic Simulator | Generates reproducible feature-space traffic scenarios. |
| Alert Management | Ingests JSONL events and stores qualifying alerts in SQLite. |
| SOC Dashboard | Provides alert monitoring, threat analytics, and incident investigation. |

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Database | SQLite |
| Testing | Pytest |
| Development Tools | VS Code, Antigravity, Jupyter Notebook |
| Version Control | Git and GitHub |

## 4. Dataset Description

**Primary Dataset:** CIC-IDS2017

**Source:** Canadian Institute for Cybersecurity, University of New Brunswick.

Dataset URL: https://www.unb.ca/cic/datasets/ids-2017.html

### Dataset Statistics

| Attribute | Value |
|---|---:|
| CSV Files | 8 |
| Total Records | 2,830,743 |
| Original Columns | 79 |
| Original Input Features | 78 |
| Retained Features | 69 |
| Excluded Features | 9 |
| Traffic Classes | 15 |

### Data Preprocessing

The preprocessing pipeline includes:

- Conversion of positive and negative infinity values into missing values.
- Median imputation.
- Removal of duplicate-header artifacts and constant features.
- Retention of 69 numeric features.
- Stratified train-validation-test splitting.
- StandardScaler transformation.
- Saving the fitted preprocessing pipeline for inference.

The preprocessing pipeline is fitted using training data only to prevent preprocessing leakage into validation and test datasets.

### Dataset Split

A stratified random split was performed using `random_state=42`.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 1,981,520 | 70% |
| Validation | 424,611 | 15% |
| Testing | 424,612 | 15% |
| **Total** | **2,830,743** | **100%** |

## 5. Machine Learning Models

Three machine learning approaches were implemented.

### 5.1 Logistic Regression

- Supervised multiclass classification.
- Used as the baseline model.
- Configured with balanced class weights.
- Provides a comparison against the more complex Random Forest model.

### 5.2 Random Forest

- Supervised multiclass classification.
- Selected as the primary prediction model.
- Configured with balanced subsample class weights.
- Predicts probabilities across 15 traffic classes.
- Used by the prediction engine for risk scoring.

### 5.3 Isolation Forest

- Unsupervised novelty detection.
- Fitted using 200,000 sampled benign training records.
- Uses a validation-calibrated anomaly threshold.
- Operates as a separate secondary novelty signal rather than replacing the supervised classifier.

## 6. Model Evaluation Results

### 6.1 Supervised Multiclass Classification

**Test Dataset:** 424,612 records.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.817591 | 0.325252 | 0.872254 | 0.386658 | 0.871575 |
| **Random Forest** | **0.996222** | **0.891745** | **0.906982** | **0.869207** | **0.997123** |

Random Forest was selected as the primary supervised model based on its validation and test performance.

Macro F1 is particularly important because the dataset contains significant class imbalance.

### 6.2 Isolation Forest Evaluation

Isolation Forest was evaluated separately as a binary benign-versus-anomalous novelty detector.

**Configuration:**

- Training records: 200,000 benign samples.
- Threshold calibration: Validation benign 10th percentile.
- Calibrated threshold: `0.031841`.

**Test Results:**

| Metric | Result |
|---|---:|
| Binary F1 | 0.487298 |
| Precision | 0.526892 |
| Recall | 0.453238 |
| False Positive Rate | 0.099840 |
| False Negative Rate | 0.546762 |

The Isolation Forest model is retained as a supplementary novelty signal. Its false-negative rate means it should not be relied upon as an independent intrusion detection mechanism.

## 7. Prediction Engine and Risk Scoring

The prediction engine integrates the fitted preprocessing pipeline and trained Random Forest model.

For each input network-flow record, it produces:

- Predicted traffic class.
- Prediction confidence.
- Class probability distribution.
- Benign probability.
- Risk score.
- Severity classification.
- Optional Isolation Forest novelty score.

### Risk Score Formula

```text
Risk Score = 100 × (1 - P(BENIGN))
```

The resulting score is bounded between 0 and 100.

### Severity Classification

| Risk Score | Severity |
|---|---|
| 0–24 | Low |
| 25–49 | Medium |
| 50–74 | High |
| 75–100 | Critical |

**Important:** This risk score is a model-derived indicator based on the predicted benign probability. It is not a calibrated probability that an attack has occurred.

## 8. Virtual Network Traffic Simulation

The system includes a local feature-space traffic simulator.

It generates reproducible benign and suspicious traffic scenarios using samples from CIC-IDS2017.

### Supported Scenarios

- Benign traffic.
- DDoS.
- PortScan.
- DoS Hulk.
- FTP-Patator.
- SSH-Patator.
- Web Attack Brute Force.

### Simulation Features

- Deterministic random seed support.
- Bounded feature perturbation.
- Original feature schema preservation.
- Model-based prediction and risk scoring.
- JSONL export.
- Synthetic-event identification.

All generated events are explicitly marked as synthetic.

The simulator does not send packets, connect to external networks, or perform real attacks.

## 9. Alert Management and SQLite Storage

Predicted traffic records are exported to JSONL and processed by the alert ingestion system.

The SQLite alert database stores:

- Alert ID.
- Creation and update timestamps.
- Scenario label.
- Predicted class.
- Prediction confidence.
- Benign probability.
- Risk score.
- Severity.
- Novelty score.
- Anomaly indicator.
- Investigation status.
- Analyst notes.
- Synthetic-event indicator.

### Alert Generation Rules

| Risk Score | Alert Behavior |
|---|---|
| Below 50 | No alert |
| 50–74 | High alert |
| 75–100 | Critical alert |

The ingestion process uses deterministic SHA-256 idempotency keys to prevent duplicate alert creation during repeated ingestion.

SQLite database initialization is handled by the database initialization logic using non-destructive table and index creation.

## 10. Streamlit SOC Dashboard

The system includes an interactive four-page SOC dashboard.

### 10.1 SOC Overview

- Total alerts.
- New alerts.
- Investigating alerts.
- Resolved alerts.
- False-positive alerts.
- High-severity alerts.
- Critical-severity alerts.
- Interactive analytics charts.

### 10.2 Alert Monitoring

- Alert table.
- Severity filters.
- Investigation status filters.
- Predicted-class filters.
- Alert ID search.
- Navigation to incident investigation.

### 10.3 Threat Analytics

- Attack-class distribution.
- Severity distribution.
- Risk-score histogram.
- Alert status distribution.
- Alert timeline.
- Average risk by predicted class.

### 10.4 Incident Investigation

- Predicted traffic class.
- Original simulation scenario label.
- Prediction confidence.
- Risk score and severity.
- Optional novelty detection information.
- Analyst status updates.
- Analyst notes.

Analyst changes are persisted in the SQLite database.

## 11. Project Setup

### Prerequisites

- Python 3.11
- Git
- Windows 10/11 or a compatible Python environment
- Recommended RAM: 16 GB
- Available disk space for the dataset, dependencies, and generated artifacts

### Clone the Repository

```powershell
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd AI-powered-cybersecurity-threat-detection-system
```

Replace the placeholder with your actual GitHub repository URL.

### Create a Virtual Environment

```powershell
python -m venv .venv
```

### Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use the environment's Python executable directly.

### Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Dataset and Model Artifacts

The CIC-IDS2017 raw dataset and generated model artifacts are not committed to the repository.

Download the dataset from the official CIC-IDS2017 source and place its eight CSV files in:

```text
data/raw/CIC-IDS2017/
```

Run the preprocessing and training workflows to generate the required local artifacts before running inference and simulation.

Refer to the project documentation for the detailed execution sequence.

## 12. Running the Project

Run commands from the repository root.

### Step 1: Run the Complete Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Step 2: Run the Prediction Demo

```powershell
.\.venv\Scripts\python.exe -m src.run_prediction
```

### Step 3: Generate Simulated DDoS Traffic

```powershell
.\.venv\Scripts\python.exe -m simulation.run_virtual_simulation --scenario ddos --samples 10 --seed 42 --export
```

The simulation runner exports a JSONL file under:

```text
data/simulated/
```

Use the exact filename printed by the simulation runner.

### Step 4: Ingest Simulated Events into SQLite

```powershell
.\.venv\Scripts\python.exe -m src.run_alert_ingestion --input "data/simulated/<GENERATED_FILENAME>.jsonl"
```

Replace `<GENERATED_FILENAME>` with the actual exported filename.

The ingestion process initializes the database when required and stores qualifying alerts.

### Step 5: Launch the SOC Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open the local address displayed by Streamlit, normally:

```text
http://localhost:8501
```

### Step 6: Investigate Alerts

1. Open Alert Monitoring.
2. Filter alerts by severity or status.
3. Select an alert for investigation.
4. Review its prediction and risk information.
5. Update its investigation status.
6. Add analyst notes.
7. Verify that changes persist after refreshing the dashboard.

## 13. Repository Structure

```text
AI-powered-cybersecurity-threat-detection-system/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── simulated/
│   └── alerts/
│
├── dashboard/
│   ├── app.py
│   ├── components.py
│   ├── data_service.py
│   └── styles.py
│
├── docs/
│
├── models/
│
├── notebooks/
│
├── reports/
│   ├── evaluation/
│   ├── figures/
│   └── incidents/
│
├── simulation/
│   ├── scenario_config.py
│   ├── traffic_simulator.py
│   ├── run_simulation.py
│   └── run_virtual_simulation.py
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── prediction_engine.py
│   ├── risk_scoring.py
│   ├── database.py
│   ├── alert_manager.py
│   └── run_alert_ingestion.py
│
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 14. Dashboard Screenshots

Screenshots should be captured from the locally running Streamlit application using representative simulated alert data.

Add screenshots to a dedicated directory such as `docs/screenshots/`.

Recommended screenshots:

### SOC Overview

Shows the dashboard KPIs, alert summaries, and analytics charts.

`![SOC Overview](docs/screenshots/soc_overview.png)`

### Alert Monitoring

Shows alert records, filters, severity, and investigation status.

`![Alert Monitoring](docs/screenshots/alert_monitoring.png)`

### Threat Analytics

Shows attack-class distribution, risk analysis, and alert trends.

`![Threat Analytics](docs/screenshots/threat_analytics.png)`

### Incident Investigation

Shows an individual alert, model prediction details, analyst notes, and status updates.

`![Incident Investigation](docs/screenshots/incident_investigation.png)`

Replace these image references with actual screenshots before publishing the final portfolio presentation.

## 15. Limitations and Ethical Considerations

This project is an educational and portfolio-oriented cybersecurity demonstration.

### Dataset Limitations

- CIC-IDS2017 is a benchmark dataset and may not represent modern enterprise network traffic.
- The stratified random split does not establish generalization to unseen capture days, networks, or production environments.
- Rare attack classes have very limited sample support.
- Heartbleed has only 11 total records, including one test record, making its class-specific evaluation statistically unreliable.
- Some minority-class metrics may vary substantially because of their small test support.

### Model Limitations

- High overall accuracy does not guarantee reliable detection across every attack class.
- The risk score is not a calibrated attack probability.
- Isolation Forest has a relatively high false-negative rate and is only a supplementary novelty signal.
- Logistic Regression did not fully converge within its configured iteration limit.
- The model has not been validated against independent external network datasets or live enterprise traffic.

### Operational Limitations

- No live packet capture.
- No external network scanning.
- No production network monitoring.
- No automated blocking or prevention.
- No claim of real-time production intrusion detection.

### Ethical Boundaries

All simulations are local and feature-space based. The project is intended for defensive cybersecurity education, experimentation, and portfolio demonstration.

## 16. Future Improvements

Potential future enhancements include:

- Evaluation using UNSW-NB15 as an independent dataset.
- Day-aware and cross-dataset generalization studies.
- Probability calibration and threshold optimization.
- Improved minority-class detection.
- Additional explainability using SHAP.
- Real-time monitoring in an explicitly authorized lab environment.
- Role-based analyst access.
- Advanced alert correlation and incident prioritization.
- Containerized deployment.
- Dashboard performance optimization.

## 17. Key Project Achievements

- Developed an end-to-end machine learning-based intrusion detection pipeline.
- Processed approximately 2.83 million CIC-IDS2017 records.
- Engineered a 69-feature preprocessing pipeline.
- Trained and compared supervised and unsupervised machine learning models.
- Achieved 99.62% Random Forest test accuracy and 0.8692 macro F1 on the specified stratified test split.
- Developed a model-based prediction and risk-scoring engine.
- Built reproducible local network traffic simulation.
- Implemented idempotent SQLite alert ingestion.
- Developed a four-page interactive Streamlit SOC dashboard.
- Implemented persistent analyst investigation and alert status updates.
- Added automated unit and integration testing.

## 18. Author and Project Purpose

This project was developed as a practical application of:

- Machine Learning.
- Python Development.
- Cybersecurity Analytics.
- Network Intrusion Detection.
- Data Engineering.
- Database Management.
- Dashboard Development.
- Software Testing and Git-based Version Control.

The objective is to demonstrate the application of machine learning and software engineering principles to a defensive cybersecurity use case.

---

**Note:** All reported model metrics are from the project's documented CIC-IDS2017 stratified test evaluation. They should not be interpreted as evidence of production detection performance.