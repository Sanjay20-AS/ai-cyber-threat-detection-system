"""Centralized scenario configurations for local virtual traffic simulation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScenarioConfig:
    """Configuration for a single simulated traffic scenario."""

    scenario_id: str
    description: str
    source_label: str
    source_file: str
    default_samples: int = 10
    seed: int = 42
    perturb: bool = True
    perturbation_scale: float = 0.01


SCENARIOS: dict[str, ScenarioConfig] = {
    "benign": ScenarioConfig(
        scenario_id="benign",
        description="Normal benign network traffic baseline",
        source_label="BENIGN",
        source_file="Monday-WorkingHours.pcap_ISCX.csv",
    ),
    "ddos": ScenarioConfig(
        scenario_id="ddos",
        description="Distributed Denial-of-Service (DDoS) attack traffic",
        source_label="DDoS",
        source_file="Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    ),
    "portscan": ScenarioConfig(
        scenario_id="portscan",
        description="Network port scanning reconnaissance traffic",
        source_label="PortScan",
        source_file="Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    ),
    "dos_hulk": ScenarioConfig(
        scenario_id="dos_hulk",
        description="DoS Hulk HTTP flood attack traffic",
        source_label="DoS Hulk",
        source_file="Wednesday-workingHours.pcap_ISCX.csv",
    ),
    "ftp_patator": ScenarioConfig(
        scenario_id="ftp_patator",
        description="FTP brute-force (FTP-Patator) attack traffic",
        source_label="FTP-Patator",
        source_file="Tuesday-WorkingHours.pcap_ISCX.csv",
    ),
    "ssh_patator": ScenarioConfig(
        scenario_id="ssh_patator",
        description="SSH brute-force (SSH-Patator) attack traffic",
        source_label="SSH-Patator",
        source_file="Tuesday-WorkingHours.pcap_ISCX.csv",
    ),
    "web_attack_brute_force": ScenarioConfig(
        scenario_id="web_attack_brute_force",
        description="Web application brute-force attack traffic",
        source_label="Web Attack \ufffd Brute Force",
        source_file="Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    ),
}


def list_scenarios() -> list[ScenarioConfig]:
    """Return all configured scenarios."""
    return list(SCENARIOS.values())


def get_scenario(scenario_id: str) -> ScenarioConfig:
    """Retrieve a scenario configuration by ID, raising ValueError if invalid."""
    key = scenario_id.strip().lower()
    if key not in SCENARIOS:
        available = ", ".join(sorted(SCENARIOS.keys()))
        raise ValueError(f"Unknown scenario '{scenario_id}'. Available: {available}")
    return SCENARIOS[key]


def validate_sample_count(samples: int) -> int:
    """Validate that requested sample count is a positive integer."""
    if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
        raise ValueError(f"Sample count must be a positive integer, got {samples!r}")
    return samples
