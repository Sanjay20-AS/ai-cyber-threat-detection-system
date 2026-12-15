"""End-to-end integration tests: Simulation -> Prediction -> JSONL -> SQLite -> Dashboard."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dashboard.data_service import (
    compute_kpis,
    fetch_alerts,
    get_alert_by_id,
    update_alert_record,
)
from simulation.run_simulation import run_simulation
from src.prediction_engine import PredictionEngine
from src.run_alert_ingestion import ingest_jsonl


def test_end_to_end_simulation_to_dashboard_persistence(tmp_path: Path) -> None:
    cols = ["f1", "f2"]
    X_raw = pd.DataFrame(
        [[0.0, 0.0]] * 10 + [[10.0, 10.0]] * 10,
        columns=cols,
    )
    y = np.array([0] * 10 + [1] * 10, dtype=np.int64)

    pipe = ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    X_proc = pipe.fit_transform(X_raw)
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_proc, y)
    iso = IsolationForest(n_estimators=10, random_state=42).fit(X_proc[:10])

    pipe_p = tmp_path / "pipe.joblib"
    rf_p = tmp_path / "rf.joblib"
    iso_p = tmp_path / "iso.joblib"
    map_p = tmp_path / "map.json"
    joblib.dump(pipe, pipe_p)
    joblib.dump(rf, rf_p)
    joblib.dump(iso, iso_p)
    map_p.write_text(
        '{"label_to_id": {"BENIGN": 0, "DDoS": 1}, "id_to_label": {"0": "BENIGN", "1": "DDoS"}}',
        encoding="utf-8",
    )

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame({"f1": [0.0, 0.1], "f2": [0.0, 0.1], "Label": ["BENIGN", "BENIGN"]}).to_csv(
        raw_dir / "Monday-WorkingHours.pcap_ISCX.csv", index=False
    )
    pd.DataFrame({"f1": [10.0, 10.1], "f2": [10.0, 10.1], "Label": ["DDoS", "DDoS"]}).to_csv(
        raw_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", index=False
    )

    engine = PredictionEngine(
        pipeline_path=pipe_p,
        model_path=rf_p,
        label_mapping_path=map_p,
        isolation_forest_path=iso_p,
        isolation_threshold=0.0,
    )

    sim_dir = tmp_path / "simulated"
    benign_res = run_simulation(
        "benign", samples=2, seed=42, dataset_dir=raw_dir, export_dir=sim_dir, engine=engine
    )
    ddos_res = run_simulation(
        "ddos", samples=2, seed=42, dataset_dir=raw_dir, export_dir=sim_dir, engine=engine
    )

    db_path = tmp_path / "alerts.db"
    stats_b = ingest_jsonl(benign_res["export_path"], db_path=db_path)
    stats_d = ingest_jsonl(ddos_res["export_path"], db_path=db_path)
    assert stats_b["low_risk_skipped"] == 2
    assert stats_d["alerts_created"] == 2

    # Repeat ingestion is idempotent
    stats_d_repeat = ingest_jsonl(ddos_res["export_path"], db_path=db_path)
    assert stats_d_repeat["alerts_created"] == 0
    assert stats_d_repeat["duplicates_skipped"] == 2

    # Dashboard data service reflects alerts and persists analyst updates
    df = fetch_alerts(db_path)
    assert compute_kpis(df)["total"] == 2
    alert_id = df["alert_id"].iloc[0]
    update_alert_record(db_path, alert_id, "Resolved", "Verified in E2E test.")
    reloaded = get_alert_by_id(db_path, alert_id)
    assert reloaded is not None
    assert reloaded["status"] == "Resolved"
    assert reloaded["analyst_notes"] == "Verified in E2E test."
