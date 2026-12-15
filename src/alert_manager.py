"""Alert-generation rules and SQLite alert lifecycle management."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.database import DEFAULT_DB_PATH, get_connection, init_db

VALID_STATUSES: tuple[str, ...] = (
    "New",
    "Investigating",
    "Resolved",
    "False Positive",
)
VALID_SEVERITIES: tuple[str, ...] = ("High", "Critical")

# Educational demonstration alert thresholds (separate from DB storage)
HIGH_ALERT_MIN_RISK = 50.0
CRITICAL_ALERT_MIN_RISK = 75.0


def evaluate_alert_rule(risk_score: float) -> str | None:
    """Apply alert-generation thresholds to a 0-100 risk score.

    Returns:
        'High' for [50, 75), 'Critical' for [75, 100], or None for < 50.
    """
    if not isinstance(risk_score, (int, float)) or isinstance(risk_score, bool):
        raise ValueError(f"risk_score must be numeric, got {risk_score!r}")
    score = float(risk_score)
    if not math.isfinite(score) or score < 0.0 or score > 100.0:
        raise ValueError(f"risk_score must be finite and within [0, 100], got {score}")

    if score < HIGH_ALERT_MIN_RISK:
        return None
    if score < CRITICAL_ALERT_MIN_RISK:
        return "High"
    return "Critical"


def compute_idempotency_key(record: dict[str, Any]) -> str:
    """Compute a deterministic idempotency key for a simulation record."""
    sim_id = record.get("simulation_id")
    rec_id = record.get("record_id")
    if sim_id and rec_id:
        raw = f"{sim_id}::{rec_id}"
    else:
        raw = json.dumps(record, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class AlertManager:
    """Manages alert creation, retrieval, filtering, and analyst updates."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def create_alert_from_record(
        self,
        record: dict[str, Any],
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        """Evaluate a prediction record and persist an alert if it qualifies."""
        risk_score = float(record["risk_score"])
        severity = evaluate_alert_rule(risk_score)
        if severity is None:
            return {"created": False, "reason": "low_risk", "alert_id": None}

        now_utc = datetime.now(timezone.utc).isoformat()
        alert_id = f"alt_{uuid.uuid4().hex[:12]}"
        idem_key = compute_idempotency_key(record)

        novelty = record.get("novelty_signal") or {}
        novelty_score = novelty.get("anomaly_score")
        is_anomaly = novelty.get("is_anomaly")

        params = (
            alert_id,
            idem_key,
            now_utc,
            now_utc,
            record.get("scenario_label"),
            str(record["predicted_label"]),
            float(record["predicted_class_confidence"]),
            float(record["benign_probability"]),
            risk_score,
            severity,
            float(novelty_score) if novelty_score is not None else None,
            int(bool(is_anomaly)) if is_anomaly is not None else None,
            "New",
            None,
            int(bool(record.get("is_synthetic", True))),
        )

        sql = """
        INSERT OR IGNORE INTO alerts (
            alert_id, idempotency_key, created_at, updated_at,
            scenario_label, predicted_class, confidence, benign_probability,
            risk_score, severity, novelty_score, is_anomaly,
            status, analyst_notes, is_synthetic
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        if conn is not None:
            cur = conn.execute(sql, params)
            created = cur.rowcount == 1
        else:
            with get_connection(self.db_path) as local_conn:
                with local_conn:
                    cur = local_conn.execute(sql, params)
                    created = cur.rowcount == 1

        if not created:
            return {"created": False, "reason": "duplicate", "alert_id": None}
        return {"created": True, "reason": "created", "alert_id": alert_id}

    def get_alert(self, alert_id: str) -> dict[str, Any] | None:
        """Retrieve a single alert by its unique alert_id."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_alerts(
        self,
        severity: str | None = None,
        status: str | None = None,
        predicted_class: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List alerts with optional parameterized filtering."""
        clauses: list[str] = []
        params: list[Any] = []

        if severity is not None:
            if severity not in VALID_SEVERITIES:
                raise ValueError(f"Invalid severity '{severity}'. Valid: {VALID_SEVERITIES}")
            clauses.append("severity = ?")
            params.append(severity)

        if status is not None:
            if status not in VALID_STATUSES:
                raise ValueError(f"Invalid status '{status}'. Valid: {VALID_STATUSES}")
            clauses.append("status = ?")
            params.append(status)

        if predicted_class is not None:
            clauses.append("predicted_class = ?")
            params.append(predicted_class)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM alerts {where_sql} ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))

        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def update_alert(
        self,
        alert_id: str,
        status: str | None = None,
        analyst_notes: str | None = None,
    ) -> dict[str, Any]:
        """Update alert status and/or analyst notes with timestamp tracking."""
        if status is None and analyst_notes is None:
            raise ValueError("At least one of status or analyst_notes must be provided.")

        updates: list[str] = []
        params: list[Any] = []

        if status is not None:
            if status not in VALID_STATUSES:
                raise ValueError(f"Invalid status '{status}'. Valid: {VALID_STATUSES}")
            updates.append("status = ?")
            params.append(status)

        if analyst_notes is not None:
            updates.append("analyst_notes = ?")
            params.append(analyst_notes)

        now_utc = datetime.now(timezone.utc).isoformat()
        updates.append("updated_at = ?")
        params.append(now_utc)
        params.append(alert_id)

        sql = f"UPDATE alerts SET {', '.join(updates)} WHERE alert_id = ?"
        with get_connection(self.db_path) as conn:
            with conn:
                cur = conn.execute(sql, tuple(params))
                if cur.rowcount == 0:
                    raise KeyError(f"Alert not found: {alert_id}")

        updated = self.get_alert(alert_id)
        assert updated is not None
        return updated
