"""Synthetic turbine blade thermal sensor dataset generator (x, y, z, t, T_sensor)."""

import csv
from pathlib import Path
from typing import Dict, List
import numpy as np

from data.blade_coordinates import sample_blade_coordinates


def generate_synthetic_thermal_dataset(
    n_sensors: int = 25,
    n_time_steps: int = 11,
    t_min: float = 0.0,
    t_max: float = 10.0,
    inlet_temp_k: float = 1250.0,
    ambient_temp_k: float = 580.0,
    thermal_conductivity: float = 28.5,
    noise_std: float = 2.0,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Generate sparse mock sensor readings (x, y, z, t, T_sensor) across the blade."""
    rng = np.random.default_rng(seed)
    coords = sample_blade_coordinates(n_surface=n_sensors, n_interior=0, seed=seed)["surface"]
    time_grid = np.linspace(t_min, t_max, n_time_steps)

    rows: List[Dict[str, float]] = []
    for t in time_grid:
        time_factor = 0.35 + 0.65 * (1.0 - np.exp(-t * (thermal_conductivity / 110.0)))
        for x, y, z in coords:
            leading_edge_bias = float(np.clip(1.0 - (x + 0.5) / 1.4, 0.0, 1.0))
            span_bias = float(np.clip((y + 2.1) / 4.2, 0.0, 1.0))
            spatial_norm = 0.55 * leading_edge_bias + 0.45 * span_bias
            t_clean = ambient_temp_k + (inlet_temp_k - ambient_temp_k) * spatial_norm * time_factor
            t_sensor = t_clean + float(rng.normal(0.0, noise_std))
            rows.append(
                {
                    "x": round(float(x), 6),
                    "y": round(float(y), 6),
                    "z": round(float(z), 6),
                    "t": round(float(t), 4),
                    "T_sensor": round(float(t_sensor), 3),
                }
            )
    return rows


def save_synthetic_dataset_csv(output_path: Path, rows: List[Dict[str, float]]) -> Path:
    """Persist generated synthetic sensor rows to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["x", "y", "z", "t", "T_sensor"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


if __name__ == "__main__":
    dataset = generate_synthetic_thermal_dataset()
    out_file = Path(__file__).resolve().parent / "synthetic_sensor_data.csv"
    save_synthetic_dataset_csv(out_file, dataset)
    print(f"Generated {len(dataset)} synthetic sensor rows -> {out_file}")
