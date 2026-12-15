"""Unit tests for simulation/scenario_config.py and simulation/traffic_simulator.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulation.scenario_config import get_scenario, list_scenarios, validate_sample_count
from simulation.traffic_simulator import TrafficSimulator


def test_scenario_config_and_validation() -> None:
    scenarios = list_scenarios()
    assert len(scenarios) == 7
    assert get_scenario("benign").source_label == "BENIGN"
    assert get_scenario("ddos").source_label == "DDoS"

    with pytest.raises(ValueError, match="Unknown scenario"):
        get_scenario("nonexistent_attack")

    assert validate_sample_count(5) == 5
    with pytest.raises(ValueError, match="positive integer"):
        validate_sample_count(0)
    with pytest.raises(ValueError, match="positive integer"):
        validate_sample_count(-3)


def test_simulator_reproducibility_schema_and_errors(tmp_path: Path) -> None:
    # Create synthetic CSV matching Monday-WorkingHours.pcap_ISCX.csv
    csv_path = tmp_path / "Monday-WorkingHours.pcap_ISCX.csv"
    df = pd.DataFrame(
        {
            " f1 ": [1.0, 2.0, 3.0, 4.0],
            " f2 ": [10.0, 20.0, 30.0, 40.0],
            " Label ": ["BENIGN", "BENIGN", "BENIGN", "BENIGN"],
        }
    )
    df.to_csv(csv_path, index=False)

    sim = TrafficSimulator(dataset_dir=tmp_path, expected_features=["f1", "f2"])
    X1, meta1 = sim.generate("benign", samples=3, seed=42, perturb=True)
    X2, _ = sim.generate("benign", samples=3, seed=42, perturb=True)
    X3, _ = sim.generate("benign", samples=3, seed=99, perturb=True)

    assert list(X1.columns) == ["f1", "f2"]
    assert "Label" not in X1.columns
    assert np.isfinite(X1.to_numpy()).all()
    pd.testing.assert_frame_equal(X1, X2)
    assert not X1.equals(X3)
    assert all(m["is_synthetic"] is True for m in meta1)

    # Missing source file for ddos
    with pytest.raises(FileNotFoundError):
        sim.generate("ddos", samples=2)


def test_discrete_integer_features_remain_integers_after_perturbation(tmp_path: Path) -> None:
    csv_path = tmp_path / "Monday-WorkingHours.pcap_ISCX.csv"
    df = pd.DataFrame(
        {
            "port": [80, 443, 8080],
            "rate": [12.34, 56.78, 90.12],
            "Label": ["BENIGN", "BENIGN", "BENIGN"],
        }
    )
    df.to_csv(csv_path, index=False)

    sim = TrafficSimulator(dataset_dir=tmp_path, expected_features=["port", "rate"])
    X_sim, _ = sim.generate("benign", samples=5, seed=42, perturb=True)
    assert pd.api.types.is_integer_dtype(X_sim["port"])
    assert (X_sim["port"] >= 0).all()
    assert pd.api.types.is_float_dtype(X_sim["rate"])
