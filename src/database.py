"""SQLite database initialization and connection management for alerts."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_DB_PATH = Path("data/alerts/alerts.db")

ALERTS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    scenario_label TEXT,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    benign_probability REAL NOT NULL,
    risk_score REAL NOT NULL,
    severity TEXT NOT NULL,
    novelty_score REAL,
    is_anomaly INTEGER,
    status TEXT NOT NULL,
    analyst_notes TEXT,
    is_synthetic INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
CREATE INDEX IF NOT EXISTS idx_alerts_predicted_class ON alerts(predicted_class);
CREATE INDEX IF NOT EXISTS idx_alerts_created_at ON alerts(created_at);
"""


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Initialize the SQLite database, creating tables and indexes if missing."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(ALERTS_SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return path


@contextmanager
def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a configured SQLite connection with clean closure."""
    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()
