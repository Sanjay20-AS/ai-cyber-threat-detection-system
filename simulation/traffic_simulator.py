"""Data-driven local feature-space traffic simulator using CIC-IDS2017."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from simulation.scenario_config import ScenarioConfig, get_scenario, validate_sample_count
from src.data_loader import read_csv_safe
from src.preprocessing import normalize_labels, replace_inf_with_nan


class TrafficSimulator:
    """Generates reproducible synthetic 69-feature flow records from CIC-IDS2017."""

    def __init__(
        self,
        dataset_dir: str | Path = "data/raw/CIC-IDS2017",
        expected_features: list[str] | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.expected_features = expected_features

    def _load_class_pool(
        self, scenario: ScenarioConfig, max_pool_rows: int = 50_000
    ) -> pd.DataFrame:
        csv_path = self.dataset_dir / scenario.source_file
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Source dataset file for scenario '{scenario.scenario_id}' not found: {csv_path}"
            )

        matched_chunks: list[pd.DataFrame] = []
        collected = 0
        for chunk in read_csv_safe(csv_path, chunksize=50_000, strip_columns=True):
            if "Label" not in chunk.columns:
                raise ValueError(f"Target column 'Label' missing in {csv_path}")
            labels = normalize_labels(chunk["Label"])
            subset = chunk.loc[labels == scenario.source_label].copy()
            if subset.empty:
                continue

            subset, _ = replace_inf_with_nan(subset)
            if self.expected_features is not None:
                missing = [c for c in self.expected_features if c not in subset.columns]
                if missing:
                    raise ValueError(
                        f"Missing expected features in {csv_path}: {missing[:5]}"
                    )
                subset = subset[self.expected_features]
            else:
                subset = subset.drop(columns=["Label"])

            subset = subset.dropna()
            if not subset.empty:
                matched_chunks.append(subset)
                collected += len(subset)
                if collected >= max_pool_rows:
                    break

        if not matched_chunks:
            raise ValueError(
                f"No valid finite rows found for label '{scenario.source_label}' in {csv_path}"
            )

        return pd.concat(matched_chunks, ignore_index=True)

    def generate(
        self,
        scenario_id: str,
        samples: int | None = None,
        seed: int | None = None,
        perturb: bool | None = None,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        """Generate synthetic feature records for the requested scenario."""
        scenario = get_scenario(scenario_id)
        n_samples = validate_sample_count(
            samples if samples is not None else scenario.default_samples
        )
        use_seed = seed if seed is not None else scenario.seed
        use_perturb = perturb if perturb is not None else scenario.perturb

        pool = self._load_class_pool(scenario)
        rng = np.random.RandomState(use_seed)
        replace = len(pool) < n_samples
        chosen_idx = rng.choice(len(pool), size=n_samples, replace=replace)
        X_sim = pool.iloc[chosen_idx].reset_index(drop=True).copy()

        if use_perturb and scenario.perturbation_scale > 0:
            int_cols = [
                col for col in X_sim.columns if pd.api.types.is_integer_dtype(pool[col])
            ]
            noise = rng.normal(
                loc=1.0, scale=scenario.perturbation_scale, size=X_sim.shape
            )
            perturbed = X_sim.to_numpy(dtype=np.float64) * noise
            # Preserve non-negativity for features that were non-negative in the sample
            non_neg_mask = (X_sim.to_numpy(dtype=np.float64) >= 0).all(axis=0)
            perturbed[:, non_neg_mask] = np.clip(perturbed[:, non_neg_mask], 0.0, None)
            X_sim = pd.DataFrame(perturbed, columns=X_sim.columns)
            for col in int_cols:
                X_sim[col] = np.rint(X_sim[col]).astype(np.int64)

        metadata = [
            {
                "record_id": f"{scenario.scenario_id}_{use_seed}_{i:04d}",
                "scenario_id": scenario.scenario_id,
                "scenario_label": scenario.source_label,
                "seed": use_seed,
                "perturbed": bool(use_perturb),
                "is_synthetic": True,
            }
            for i in range(n_samples)
        ]
        return X_sim, metadata
