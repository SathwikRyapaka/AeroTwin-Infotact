"""Generate 12 strategic mock thermocouple sensor readings with Gaussian +-1.5 K noise."""

import csv
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUTPUT = _REPO_ROOT / "datasets" / "datasetv03" / "data" / "sensors_12_noise15K.csv"

# 12 strategic blade coordinates (x_chord_m, y_thick_m, z_span_m, zone_label)
STRATEGIC_SENSORS: List[Tuple[float, float, float, str]] = [
    (0.002, 0.001, 0.010, "root_leading_edge"),
    (0.025, 0.003, 0.010, "root_midchord"),
    (0.046, 0.001, 0.010, "root_trailing_edge"),
    (0.002, 0.002, 0.035, "lower_span_leading_edge"),
    (0.025, 0.004, 0.035, "lower_span_midchord"),
    (0.046, 0.001, 0.035, "lower_span_trailing_edge"),
    (0.002, 0.002, 0.060, "hotspot_60pct_leading_edge"),
    (0.024, 0.004, 0.060, "hotspot_60pct_midchord"),
    (0.045, 0.001, 0.060, "hotspot_60pct_trailing_edge"),
    (0.003, 0.001, 0.092, "tip_leading_edge"),
    (0.024, 0.002, 0.092, "tip_midchord"),
    (0.044, 0.001, 0.092, "tip_trailing_edge"),
]


def generate_12_sensor_dataset(
    output_path: Path = _DEFAULT_OUTPUT,
    noise_std_k: float = 1.5,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate transient noisy thermocouple readings across t in [0.5, 10.0] s."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0.5, 10.0, 20)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for sid, (x, y, z, zone) in enumerate(STRATEGIC_SENSORS, start=1):
        span_frac = z / 0.10
        chord_frac = x / 0.05
        # Spanwise gas peak around 60% span, higher heat flux near leading edge
        t_gas = 300.0 + 950.0 * np.exp(-((span_frac - 0.60) ** 2) / 0.25) * (1.0 - 0.22 * chord_frac)
        tau = 2.8 + 1.4 * chord_frac

        for t in times:
            t_clean = 300.0 + (t_gas - 300.0) * (1.0 - np.exp(-t / tau))
            t_measured = t_clean + float(rng.normal(0.0, noise_std_k))
            rows.append(
                {
                    "sensor_id": sid,
                    "zone": zone,
                    "x": f"{x:.6f}",
                    "y": f"{y:.6f}",
                    "z": f"{z:.6f}",
                    "t": f"{t:.2f}",
                    "T_measured": f"{t_measured:.4f}",
                    "on_surface": 1,
                }
            )

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sensor_id", "zone", "x", "y", "z", "t", "T_measured", "on_surface"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return {
        "output_path": str(output_path),
        "num_sensors": len(STRATEGIC_SENSORS),
        "num_rows": len(rows),
        "noise_std_k": noise_std_k,
    }


if __name__ == "__main__":
    print(generate_12_sensor_dataset())
