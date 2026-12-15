"""Unit tests for src/run_alert_ingestion.py using temporary SQLite databases."""

import json
from pathlib import Path

from src.run_alert_ingestion import ingest_jsonl


def test_ingest_valid_mixed_and_idempotent(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "sim.jsonl"
    db_path = tmp_path / "alerts.db"

    records = [
        json.dumps(
            {
                "simulation_id": "s1",
                "record_id": "r1",
                "scenario_label": "BENIGN",
                "predicted_label": "BENIGN",
                "predicted_class_confidence": 0.99,
                "benign_probability": 0.99,
                "risk_score": 1.0,
            }
        ),
        json.dumps(
            {
                "simulation_id": "s1",
                "record_id": "r2",
                "scenario_label": "DDoS",
                "predicted_label": "DDoS",
                "predicted_class_confidence": 0.95,
                "benign_probability": 0.05,
                "risk_score": 95.0,
            }
        ),
        "{malformed json",
        json.dumps({"simulation_id": "s1", "record_id": "r3"}),  # missing fields
    ]
    jsonl_path.write_text("\n".join(records) + "\n", encoding="utf-8")

    stats1 = ingest_jsonl(jsonl_path, db_path=db_path)
    assert stats1["total_read"] == 4
    assert stats1["accepted"] == 2
    assert stats1["alerts_created"] == 1
    assert stats1["low_risk_skipped"] == 1
    assert stats1["invalid_records"] == 2

    # Repeat ingestion -> idempotent
    stats2 = ingest_jsonl(jsonl_path, db_path=db_path)
    assert stats2["alerts_created"] == 0
    assert stats2["duplicates_skipped"] == 1


def test_ingest_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    stats = ingest_jsonl(empty_file, db_path=tmp_path / "alerts.db")
    assert stats["total_read"] == 0
    assert stats["alerts_created"] == 0
