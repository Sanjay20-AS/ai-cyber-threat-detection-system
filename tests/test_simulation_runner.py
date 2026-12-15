"""Unit tests for simulation/run_simulation.py."""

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

from simulation.run_simulation import run_simulation
from src.prediction_engine import PredictionEngine


@pytest.fixture()
def sim_env(tmp_path: Path) -> tuple[Path, PredictionEngine]:
    cols = ["f1", "f2"]
    rng = np.random.RandomState(42)
    X_raw = pd.DataFrame(rng.randn(20, 2), columns=cols)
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
        json.dumps(
            {
                "label_to_id": {"BENIGN": 0, "DDoS": 1},
                "id_to_label": {"0": "BENIGN", "1": "DDoS"},
            }
        ),
        encoding="utf-8",
    )

    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    pd.DataFrame({"f1": [0.1, 0.2], "f2": [0.3, 0.4], "Label": ["BENIGN", "BENIGN"]}).to_csv(
        data_dir / "Monday-WorkingHours.pcap_ISCX.csv", index=False
    )

    engine = PredictionEngine(
        pipeline_path=pipe_p,
        model_path=rf_p,
        label_mapping_path=map_p,
        isolation_forest_path=iso_p,
        isolation_threshold=0.0,
    )
    return data_dir, engine


def test_run_simulation_and_export(tmp_path: Path, sim_env: tuple[Path, PredictionEngine]) -> None:
    data_dir, engine = sim_env
    export_dir = tmp_path / "simulated"

    res = run_simulation(
        scenario_id="benign",
        samples=3,
        seed=42,
        dataset_dir=data_dir,
        export_dir=export_dir,
        engine=engine,
    )
    assert res["total_records"] == 3
    assert res["export_path"] is not None
    exported_file = Path(res["export_path"])
    assert exported_file.exists()

    lines = exported_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert first["is_synthetic"] is True
    assert first["scenario_label"] == "BENIGN"
    assert "predicted_label" in first
    assert "risk_score" in first
    assert "severity" in first


def test_run_simulation_refuses_overwrite(
    tmp_path: Path,
    sim_env: tuple[Path, PredictionEngine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, engine = sim_env
    export_dir = tmp_path / "simulated"
    export_dir.mkdir()

    # Force deterministic simulation_id so we can pre-create the exact target file
    class _FixedUUID:
        hex = "deadbeef1234"

    monkeypatch.setattr("simulation.run_simulation.uuid.uuid4", lambda: _FixedUUID())
    from datetime import datetime, timezone

    fixed_dt = datetime(2026, 12, 16, 0, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "simulation.run_simulation.datetime",
        type("FixedDT", (), {"now": staticmethod(lambda tz=None: fixed_dt)}),
    )

    target_file = export_dir / "sim_20261216_000000_deadbe_benign.jsonl"
    target_file.write_text("original_content\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_simulation(
            scenario_id="benign",
            samples=2,
            seed=42,
            dataset_dir=data_dir,
            export_dir=export_dir,
            engine=engine,
        )

    assert target_file.read_text(encoding="utf-8") == "original_content\n"
