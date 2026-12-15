# Phase 6: Virtual Network Traffic Simulation

## 1. Architecture & Scope

- **Feature-Space Simulation:** Generates synthetic 69-feature network-flow records locally in memory by sampling from CIC-IDS2017 and applying optional bounded numerical perturbations (`N(1.0, 0.01)`).
- **No Real Network Traffic:** Does not send packets, open sockets, scan hosts, or interact with external systems.
- **Not Independent Generalization Evidence:** Dataset-derived synthetic samples are for controlled testing and demonstration only; model predictions are not confirmed security incidents.

## 2. Supported Scenarios

| Scenario ID | Source Label | Source CSV |
|---|---|---|
| `benign` | `BENIGN` | `Monday-WorkingHours.pcap_ISCX.csv` |
| `ddos` | `DDoS` | `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` |
| `portscan` | `PortScan` | `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` |
| `dos_hulk` | `DoS Hulk` | `Wednesday-workingHours.pcap_ISCX.csv` |
| `ftp_patator` | `FTP-Patator` | `Tuesday-WorkingHours.pcap_ISCX.csv` |
| `ssh_patator` | `SSH-Patator` | `Tuesday-WorkingHours.pcap_ISCX.csv` |
| `web_attack_brute_force` | `Web Attack  Brute Force` | `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` |

## 3. CLI Usage

```powershell
.\.venv\Scripts\python.exe -m simulation.run_virtual_simulation --list-scenarios
.\.venv\Scripts\python.exe -m simulation.run_virtual_simulation --scenario benign --samples 10 --seed 42
.\.venv\Scripts\python.exe -m simulation.run_virtual_simulation --scenario ddos --samples 10 --seed 42 --export
```

Exports are written to `data/simulated/<simulation_id>_<scenario_id>.jsonl` without overwriting existing files.
