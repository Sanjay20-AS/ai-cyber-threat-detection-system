# Phase 7: Alert Management and SQLite Storage

## 1. Architecture & Database Schema

Alerts are persisted locally in SQLite (`data/alerts/alerts.db`, gitignored) via `src/database.py` and managed by `src/alert_manager.py`.

### `alerts` Table
- `alert_id` (`TEXT PRIMARY KEY`): Unique identifier (`alt_<hex>`).
- `idempotency_key` (`TEXT UNIQUE NOT NULL`): SHA-256 of `simulation_id::record_id` (or canonical JSON) to prevent duplicate alerts on repeat ingestion.
- `created_at`, `updated_at` (`TEXT NOT NULL`): UTC ISO-8601 timestamps.
- `scenario_label` (`TEXT`), `predicted_class` (`TEXT NOT NULL`): Kept strictly separate.
- `confidence`, `benign_probability`, `risk_score` (`REAL NOT NULL`).
- `severity` (`TEXT NOT NULL`): `High` or `Critical`.
- `novelty_score` (`REAL`), `is_anomaly` (`INTEGER`): Supplementary Isolation Forest context.
- `status` (`TEXT NOT NULL`): `New`, `Investigating`, `Resolved`, or `False Positive`.
- `analyst_notes` (`TEXT`), `is_synthetic` (`INTEGER NOT NULL DEFAULT 1`).
- **Indexes:** `idx_alerts_severity`, `idx_alerts_status`, `idx_alerts_predicted_class`, `idx_alerts_created_at`.

## 2. Alert-Generation Rules (Educational Defaults)

- `risk_score < 50`: No alert created.
- `50 <= risk_score < 75`: **High** alert.
- `75 <= risk_score <= 100`: **Critical** alert.

## 3. CLI Usage

```powershell
.\.venv\Scripts\python.exe -m src.run_alert_ingestion --input data/simulated/<file>.jsonl
```

## 4. Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
