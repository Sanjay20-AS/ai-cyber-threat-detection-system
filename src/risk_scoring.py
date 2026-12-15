"""Transparent, model-derived risk scoring and analyst severity banding."""

from __future__ import annotations

import math
from typing import Any

# Centralized analyst-defined severity bands: (min_inclusive, max_exclusive, label)
SEVERITY_BANDS: tuple[tuple[float, float, str], ...] = (
    (0.0, 25.0, "Low"),
    (25.0, 50.0, "Medium"),
    (50.0, 75.0, "High"),
    (75.0, 100.01, "Critical"),
)

RISK_INDICATOR_NOTE = (
    "Uncalibrated model-derived risk indicator (100 * (1 - P(BENIGN))); "
    "not a verified attack probability or proof of malicious activity."
)


def compute_risk_score(benign_probability: float, decimals: int = 2) -> float:
    """Compute clamped 0-100 risk score from predicted BENIGN probability."""
    if not math.isfinite(benign_probability):
        raise ValueError(f"benign_probability must be finite, got {benign_probability}")
    raw_score = 100.0 * (1.0 - float(benign_probability))
    clamped = max(0.0, min(100.0, raw_score))
    return round(clamped, decimals)


def assign_severity(risk_score: float) -> str:
    """Map a 0-100 risk score to an analyst-defined severity band."""
    if not math.isfinite(risk_score) or risk_score < 0.0 or risk_score > 100.0:
        raise ValueError(f"risk_score must be within [0, 100], got {risk_score}")
    for low, high, label in SEVERITY_BANDS:
        if low <= risk_score < high:
            return label
    return "Critical"


def score_flow_risk(
    class_probabilities: dict[str, float],
    benign_label: str = "BENIGN",
) -> dict[str, Any]:
    """Derive risk score and severity from class probabilities using BENIGN lookup."""
    if benign_label not in class_probabilities:
        raise KeyError(
            f"'{benign_label}' not found in class_probabilities; cannot compute risk score."
        )
    benign_prob = float(class_probabilities[benign_label])
    risk_score = compute_risk_score(benign_prob)
    severity = assign_severity(risk_score)
    return {
        "benign_probability": round(benign_prob, 6),
        "risk_score": risk_score,
        "severity": severity,
        "risk_note": RISK_INDICATOR_NOTE,
    }
