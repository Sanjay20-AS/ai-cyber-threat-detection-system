"""Orchestration layer integrating TrafficSimulator with Phase 5 PredictionEngine."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simulation.traffic_simulator import TrafficSimulator
from src.prediction_engine import PredictionEngine


def run_simulation(
    scenario_id: str,
    samples: int | None = None,
    seed: int | None = None,
    perturb: bool | None = None,
    dataset_dir: str | Path = "data/raw/CIC-IDS2017",
    export_dir: str | Path | None = None,
    engine: PredictionEngine | None = None,
) -> dict[str, Any]:
    """Generate synthetic flows, run PredictionEngine, and optionally export JSONL."""
    active_engine = engine if engine is not None else PredictionEngine()
    simulator = TrafficSimulator(
        dataset_dir=dataset_dir,
        expected_features=active_engine.expected_features,
    )

    X_sim, meta_list = simulator.generate(
        scenario_id=scenario_id,
        samples=samples,
        seed=seed,
        perturb=perturb,
    )
    predictions = active_engine.predict(X_sim)

    sim_id = f"sim_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    records: list[dict[str, Any]] = []
    for meta, pred in zip(meta_list, predictions):
        records.append(
            {
                "simulation_id": sim_id,
                "record_id": meta["record_id"],
                "scenario_id": meta["scenario_id"],
                "scenario_label": meta["scenario_label"],
                "is_synthetic": True,
                "predicted_label": pred["predicted_label"],
                "predicted_class_confidence": pred["predicted_class_confidence"],
                "benign_probability": pred["benign_probability"],
                "risk_score": pred["risk_score"],
                "severity": pred["severity"],
                "novelty_signal": pred.get("novelty_signal"),
            }
        )

    export_path: Path | None = None
    if export_dir is not None:
        out_dir = Path(export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        export_path = out_dir / f"{sim_id}_{scenario_id}.jsonl"
        if export_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {export_path}")
        with open(export_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    return {
        "simulation_id": sim_id,
        "scenario_id": scenario_id,
        "total_records": len(records),
        "export_path": str(export_path) if export_path else None,
        "records": records,
    }
