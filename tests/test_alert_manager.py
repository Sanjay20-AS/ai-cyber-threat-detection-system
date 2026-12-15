"""Unit tests for src/alert_manager.py using temporary SQLite databases."""

from pathlib import Path

import pytest

from src.alert_manager import AlertManager, evaluate_alert_rule


def _sample_record(
    record_id: str = "rec_001",
    risk_score: float = 85.0,
    predicted_label: str = "DDoS",
) -> dict:
    return {
        "simulation_id": "sim_test",
        "record_id": record_id,
        "scenario_label": "DDoS",
        "predicted_label": predicted_label,
        "predicted_class_confidence": 0.95,
        "benign_probability": 1.0 - (risk_score / 100.0),
        "risk_score": risk_score,
        "is_synthetic": True,
        "novelty_signal": {"anomaly_score": -0.05, "is_anomaly": True},
    }


def test_evaluate_alert_rule_thresholds_and_validation() -> None:
    assert evaluate_alert_rule(0.0) is None
    assert evaluate_alert_rule(49.99) is None
    assert evaluate_alert_rule(50.0) == "High"
    assert evaluate_alert_rule(74.99) == "High"
    assert evaluate_alert_rule(75.0) == "Critical"
    assert evaluate_alert_rule(100.0) == "Critical"

    with pytest.raises(ValueError):
        evaluate_alert_rule(-1.0)
    with pytest.raises(ValueError):
        evaluate_alert_rule(101.0)
    with pytest.raises(ValueError):
        evaluate_alert_rule(float("nan"))


def test_alert_lifecycle_filtering_and_dedup(tmp_path: Path) -> None:
    mgr = AlertManager(db_path=tmp_path / "alerts.db")

    # Low risk -> no alert
    low = mgr.create_alert_from_record(_sample_record("r_low", risk_score=20.0))
    assert low["created"] is False
    assert low["reason"] == "low_risk"

    # High & Critical alerts
    high = mgr.create_alert_from_record(_sample_record("r_high", risk_score=60.0))
    crit = mgr.create_alert_from_record(_sample_record("r_crit", risk_score=90.0))
    assert high["created"] is True
    assert crit["created"] is True

    # Duplicate prevention
    dup = mgr.create_alert_from_record(_sample_record("r_crit", risk_score=90.0))
    assert dup["created"] is False
    assert dup["reason"] == "duplicate"

    # Filtering
    assert len(mgr.list_alerts(severity="High")) == 1
    assert len(mgr.list_alerts(severity="Critical")) == 1
    assert len(mgr.list_alerts(status="New")) == 2
    assert len(mgr.list_alerts(predicted_class="DDoS")) == 2

    with pytest.raises(ValueError, match="Invalid severity"):
        mgr.list_alerts(severity="Low")
    with pytest.raises(ValueError, match="Invalid status"):
        mgr.list_alerts(status="Closed")

    # Update status & analyst notes
    before = mgr.get_alert(crit["alert_id"])
    assert before is not None
    updated = mgr.update_alert(
        crit["alert_id"], status="Investigating", analyst_notes="Checking flow."
    )
    assert updated["status"] == "Investigating"
    assert updated["analyst_notes"] == "Checking flow."
    assert updated["updated_at"] >= before["updated_at"]
