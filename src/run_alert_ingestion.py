"""Simulation JSONL ingestion into SQLite alert storage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.alert_manager import AlertManager
from src.database import DEFAULT_DB_PATH, get_connection

REQUIRED_FIELDS = (
    "predicted_label",
    "predicted_class_confidence",
    "benign_probability",
    "risk_score",
)


def ingest_jsonl(
    jsonl_path: str | Path,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Ingest a simulation JSONL file into SQLite inside a transaction."""
    in_path = Path(jsonl_path)
    if not in_path.exists() or not in_path.is_file():
        raise FileNotFoundError(f"Simulation JSONL file not found: {in_path}")

    manager = AlertManager(db_path=db_path)
    stats = {
        "total_read": 0,
        "accepted": 0,
        "alerts_created": 0,
        "duplicates_skipped": 0,
        "low_risk_skipped": 0,
        "invalid_records": 0,
        "errors": [],
    }

    with get_connection(manager.db_path) as conn:
        with conn:
            with open(in_path, "r", encoding="utf-8") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    stats["total_read"] += 1

                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        stats["invalid_records"] += 1
                        stats["errors"].append(f"Line {line_no}: malformed JSON ({exc})")
                        continue

                    if not isinstance(record, dict):
                        stats["invalid_records"] += 1
                        stats["errors"].append(f"Line {line_no}: record must be a JSON object")
                        continue

                    missing = [k for k in REQUIRED_FIELDS if k not in record]
                    if missing:
                        stats["invalid_records"] += 1
                        stats["errors"].append(
                            f"Line {line_no}: missing required fields {missing}"
                        )
                        continue

                    try:
                        outcome = manager.create_alert_from_record(record, conn=conn)
                    except (ValueError, TypeError) as exc:
                        stats["invalid_records"] += 1
                        stats["errors"].append(f"Line {line_no}: invalid field value ({exc})")
                        continue

                    stats["accepted"] += 1
                    if outcome["created"]:
                        stats["alerts_created"] += 1
                    elif outcome["reason"] == "duplicate":
                        stats["duplicates_skipped"] += 1
                    elif outcome["reason"] == "low_risk":
                        stats["low_risk_skipped"] += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest simulation JSONL predictions into SQLite alert storage."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to simulation JSONL file.",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(DEFAULT_DB_PATH),
        help=f"Path to SQLite database (default: {DEFAULT_DB_PATH}).",
    )
    args = parser.parse_args()

    stats = ingest_jsonl(args.input, db_path=args.db)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
