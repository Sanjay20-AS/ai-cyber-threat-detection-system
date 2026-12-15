"""CLI demonstration for Phase 6 Virtual Network Traffic Simulation."""

from __future__ import annotations

import argparse
from collections import Counter

from simulation.run_simulation import run_simulation
from simulation.scenario_config import list_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local feature-space virtual network traffic simulation."
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="List all available simulation scenarios and exit.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="benign",
        help="Scenario ID to simulate (default: benign).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="Number of synthetic flow records to generate (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--no-perturb",
        action="store_true",
        help="Disable bounded numerical perturbation.",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export simulation results to data/simulated/ as JSONL.",
    )
    args = parser.parse_args()

    if args.list_scenarios:
        print("Available Simulation Scenarios:")
        for sc in list_scenarios():
            print(f"  - {sc.scenario_id}: {sc.description} (source: {sc.source_label!r})")
        return

    print("=" * 64)
    print("SIMULATED TRAFFIC — NOT LIVE NETWORK OBSERVATIONS")
    print("=" * 64)

    result = run_simulation(
        scenario_id=args.scenario,
        samples=args.samples,
        seed=args.seed,
        perturb=not args.no_perturb,
        export_dir="data/simulated" if args.export else None,
    )

    pred_counts = Counter(r["predicted_label"] for r in result["records"])
    sev_counts = Counter(r["severity"] for r in result["records"])
    avg_risk = sum(r["risk_score"] for r in result["records"]) / len(result["records"])

    print(f"Simulation ID:     {result['simulation_id']}")
    print(f"Scenario:          {result['scenario_id']}")
    print(f"Records generated: {result['total_records']} (synthetic)")
    print(f"Predicted labels:  {dict(pred_counts)}")
    print(f"Severity counts:   {dict(sev_counts)}")
    print(f"Mean risk score:   {avg_risk:.2f}")
    if result["export_path"]:
        print(f"Exported to:       {result['export_path']}")


if __name__ == "__main__":
    main()
