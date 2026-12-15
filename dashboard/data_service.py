"""Data-access layer for the SOC dashboard, reusing Phase 7 AlertManager."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.alert_manager import AlertManager, VALID_SEVERITIES, VALID_STATUSES
from src.database import DEFAULT_DB_PATH

ALERT_COLUMNS = [
    "alert_id",
    "created_at",
    "updated_at",
    "scenario_label",
    "predicted_class",
    "confidence",
    "benign_probability",
    "risk_score",
    "severity",
    "novelty_score",
    "is_anomaly",
    "status",
    "analyst_notes",
    "is_synthetic",
]


def database_exists(db_path: str | Path = DEFAULT_DB_PATH) -> bool:
    """Return True if the SQLite database file exists without creating it."""
    path = Path(db_path)
    return path.exists() and path.is_file()


def fetch_alerts(
    db_path: str | Path = DEFAULT_DB_PATH,
    severity: str | None = None,
    status: str | None = None,
    predicted_class: str | None = None,
    search_id: str | None = None,
    limit: int = 500,
) -> pd.DataFrame:
    """Fetch alerts from SQLite into a DataFrame without modifying the DB."""
    if not database_exists(db_path):
        return pd.DataFrame(columns=ALERT_COLUMNS)

    manager = AlertManager(db_path=db_path)
    rows = manager.list_alerts(
        severity=severity if severity and severity != "All" else None,
        status=status if status and status != "All" else None,
        predicted_class=predicted_class if predicted_class and predicted_class != "All" else None,
        limit=limit,
    )
    if not rows:
        return pd.DataFrame(columns=ALERT_COLUMNS)

    df = pd.DataFrame(rows)
    if search_id:
        query = search_id.strip().lower()
        df = df[df["alert_id"].str.lower().str.contains(query, na=False)]
    return df.reset_index(drop=True)


def compute_kpis(df: pd.DataFrame) -> dict[str, int]:
    """Compute SOC KPI counts from an alerts DataFrame."""
    if df.empty:
        return {
            "total": 0,
            "new": 0,
            "investigating": 0,
            "resolved": 0,
            "false_positive": 0,
            "high": 0,
            "critical": 0,
        }

    return {
        "total": int(len(df)),
        "new": int((df["status"] == "New").sum()),
        "investigating": int((df["status"] == "Investigating").sum()),
        "resolved": int((df["status"] == "Resolved").sum()),
        "false_positive": int((df["status"] == "False Positive").sum()),
        "high": int((df["severity"] == "High").sum()),
        "critical": int((df["severity"] == "Critical").sum()),
    }


def get_alert_by_id(
    db_path: str | Path,
    alert_id: str,
) -> dict[str, Any] | None:
    """Retrieve a single alert by ID if the database exists."""
    if not database_exists(db_path):
        return None
    manager = AlertManager(db_path=db_path)
    return manager.get_alert(alert_id)


def update_alert_record(
    db_path: str | Path,
    alert_id: str,
    status: str,
    analyst_notes: str,
) -> dict[str, Any]:
    """Persist analyst status and notes updates via AlertManager."""
    if not database_exists(db_path):
        raise FileNotFoundError(f"Alert database not found: {db_path}")
    manager = AlertManager(db_path=db_path)
    return manager.update_alert(alert_id, status=status, analyst_notes=analyst_notes)


__all__ = [
    "ALERT_COLUMNS",
    "VALID_SEVERITIES",
    "VALID_STATUSES",
    "compute_kpis",
    "database_exists",
    "fetch_alerts",
    "get_alert_by_id",
    "update_alert_record",
]
