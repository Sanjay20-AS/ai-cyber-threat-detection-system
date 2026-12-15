"""Unit tests for src/risk_scoring.py."""

import pytest

from src.risk_scoring import assign_severity, compute_risk_score, score_flow_risk


def test_compute_risk_score_boundaries() -> None:
    assert compute_risk_score(1.0) == 0.0
    assert compute_risk_score(0.0) == 100.0
    assert compute_risk_score(0.75) == 25.0
    # Clamping
    assert compute_risk_score(1.2) == 0.0
    assert compute_risk_score(-0.1) == 100.0


def test_assign_severity_all_bands() -> None:
    assert assign_severity(0.0) == "Low"
    assert assign_severity(24.99) == "Low"
    assert assign_severity(25.0) == "Medium"
    assert assign_severity(49.99) == "Medium"
    assert assign_severity(50.0) == "High"
    assert assign_severity(74.99) == "High"
    assert assign_severity(75.0) == "Critical"
    assert assign_severity(100.0) == "Critical"


def test_score_flow_risk_uses_benign_key() -> None:
    probs = {"DDoS": 0.8, "BENIGN": 0.2}
    res = score_flow_risk(probs)
    assert res["benign_probability"] == 0.2
    assert res["risk_score"] == 80.0
    assert res["severity"] == "Critical"

    with pytest.raises(KeyError):
        score_flow_risk({"DDoS": 1.0})
