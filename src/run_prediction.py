"""CLI demonstration of Phase 5 Prediction Engine and Risk Scoring."""

from __future__ import annotations

import json
from pathlib import Path

from src.data_loader import read_csv_safe
from src.prediction_engine import PredictionEngine


def main() -> None:
    print("=" * 60)
    print("DEMONSTRATION ONLY — NOT LIVE NETWORK DETECTION")
    print("=" * 60)

    engine = PredictionEngine()
    sample_csv = Path(
        "data/raw/CIC-IDS2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    )
    if not sample_csv.exists():
        print(
            f"Sample dataset not found at {sample_csv}. "
            "Provide a valid 69-feature CIC-IDS2017 flow dict to PredictionEngine.predict()."
        )
        return

    df_raw = read_csv_safe(sample_csv, nrows=1, strip_columns=True)
    actual_label = str(df_raw["Label"].iloc[0]).strip()
    X_sample = df_raw[engine.expected_features]

    results = engine.predict(X_sample)
    res = results[0]

    print(f"Source file (read-only): {sample_csv.name}")
    print(f"Ground-truth label:      {actual_label}")
    print(f"Predicted label:         {res['predicted_label']}")
    print(f"Class confidence:        {res['predicted_class_confidence']:.6f}")
    print(f"BENIGN probability:      {res['benign_probability']:.6f}")
    print(f"Risk score (0-100):      {res['risk_score']}")
    print(f"Severity:                {res['severity']}")
    if "novelty_signal" in res:
        ns = res["novelty_signal"]
        print(
            f"Novelty signal:          score={ns['anomaly_score']}, "
            f"threshold={ns['threshold']}, is_anomaly={ns['is_anomaly']}"
        )
    print("\nFull JSON-serializable response (truncated probabilities):")
    summary = {k: v for k, v in res.items() if k != "class_probabilities"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
