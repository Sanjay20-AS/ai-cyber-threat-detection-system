"""Unit tests for src/database.py using temporary SQLite databases."""

import sqlite3
from pathlib import Path

import pytest

from src.database import get_connection, init_db


def test_init_db_creates_table_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "test_alerts.db"
    init_db(db_path)
    assert db_path.exists()

    with get_connection(db_path) as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
    assert "alerts" in tables
    assert "idx_alerts_severity" in indexes
    assert "idx_alerts_status" in indexes


def test_transaction_rollback_and_connection_closure(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "rollback.db")

    with pytest.raises(RuntimeError):
        with get_connection(db_path) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO alerts (
                        alert_id, idempotency_key, created_at, updated_at,
                        predicted_class, confidence, benign_probability,
                        risk_score, severity, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("alt_1", "k1", "t", "t", "DDoS", 0.9, 0.1, 90.0, "Critical", "New"),
                )
                raise RuntimeError("Simulated failure")

    with get_connection(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
    assert count == 0
