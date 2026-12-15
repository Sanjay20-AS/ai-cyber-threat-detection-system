"""Unit tests for dashboard/data_service.py using temporary SQLite databases."""

from pathlib import Path

import pytest

from dashboard.data_service import (
    compute_kpis,
    database_exists,
    fetch_alerts,
    get_alert_by_id,
    update_alert_record,
)
from src.alert_manager import AlertManager
from src.database import init_db


def test_missing_and_empty_database(tmp_path: Path) -> None:
    missing_db = tmp_path / "missing.db"
    assert database_exists(missing_db) is False
    df_missing = fetch_alerts(missing_db)
    assert df_missing.empty
    assert compute_kpis(df_missing)["total"] == 0
    assert get_alert_by_id(missing_db, "alt_none") is None

    with pytest.raises(FileNotFoundError):
        update_alert_record(missing_db, "alt_none", "Resolved", "note")

    empty_db = init_db(tmp_path / "empty.db")
    assert database_exists(empty_db) is True
    assert fetch_alerts(empty_db).empty


def test_dashboard_data_service_kpis_filtering_and_updates(tmp_path: Path) -> None:
    db_path = tmp_path / "alerts.db"
    mgr = AlertManager(db_path=db_path)

    r1 = mgr.create_alert_from_record(
        {
            "simulation_id": "s1",
            "record_id": "1",
            "scenario_label": "DDoS",
            "predicted_label": "DDoS",
            "predicted_class_confidence": 0.95,
            "benign_probability": 0.05,
            "risk_score": 95.0,
        }
    )
    r2 = mgr.create_alert_from_record(
        {
            "simulation_id": "s1",
            "record_id": "2",
            "scenario_label": "PortScan",
            "predicted_label": "PortScan",
            "predicted_class_confidence": 0.65,
            "benign_probability": 0.35,
            "risk_score": 65.0,
        }
    )

    df_all = fetch_alerts(db_path)
    kpis = compute_kpis(df_all)
    assert kpis["total"] == 2
    assert kpis["new"] == 2
    assert kpis["critical"] == 1
    assert kpis["high"] == 1

    # Filtering & search
    assert len(fetch_alerts(db_path, severity="Critical")) == 1
    assert len(fetch_alerts(db_path, predicted_class="PortScan")) == 1
    assert len(fetch_alerts(db_path, search_id=r1["alert_id"])) == 1

    # Retrieval & update persistence
    updated = update_alert_record(db_path, r2["alert_id"], "Investigating", "PortScan review")
    assert updated["status"] == "Investigating"
    assert updated["analyst_notes"] == "PortScan review"
    reloaded = get_alert_by_id(db_path, r2["alert_id"])
    assert reloaded is not None
    assert reloaded["status"] == "Investigating"


def test_open_in_incident_investigation_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "ui_alerts.db"
    mgr = AlertManager(db_path=db_path)
    created = mgr.create_alert_from_record(
        {
            "simulation_id": "s_ui",
            "record_id": "1",
            "scenario_label": "DDoS",
            "predicted_label": "DDoS",
            "predicted_class_confidence": 0.95,
            "benign_probability": 0.05,
            "risk_score": 95.0,
        }
    )
    alert_id = created["alert_id"]

    monkeypatch.setattr("src.database.DEFAULT_DB_PATH", db_path)
    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(app_path).run(timeout=30)
    assert not at.exception

    # Navigate to Alert Monitoring
    at.radio[0].set_value("Alert Monitoring").run(timeout=30)
    assert not at.exception

    # Click "Open in Incident Investigation"
    open_btn = [b for b in at.button if b.label == "Open in Incident Investigation"][0]
    open_btn.click().run(timeout=30)

    assert not at.exception
    assert at.session_state["selected_alert_id"] == alert_id
    assert at.session_state["nav_page"] == "Incident Investigation"
    assert [h.value for h in at.header] == ["Incident Investigation"]
