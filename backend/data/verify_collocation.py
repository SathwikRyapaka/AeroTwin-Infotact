"""Verify collocation point distribution and plot 3D point cloud coverage across blade span."""

import csv
from pathlib import Path
from typing import Dict, Optional, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_COLLOCATION_CSV = _REPO_ROOT / "datasets" / "datasetv03" / "data" / "collocation_points.csv"
_FALLBACK_COLLOCATION_CSV = _REPO_ROOT / "backend" / "data" / "collocation_points.csv"
_DEFAULT_PLOT_PATH = _REPO_ROOT / "results" / "collocation_coverage.png"


def load_collocation_points(csv_path: Optional[Union[str, Path]] = None) -> np.ndarray:
    """Load (N, 4) [x, y, z, t] collocation points from CSV."""
    if csv_path is not None:
        path = Path(csv_path)
    elif _DEFAULT_COLLOCATION_CSV.exists():
        path = _DEFAULT_COLLOCATION_CSV
    else:
        path = _FALLBACK_COLLOCATION_CSV

    if not path.exists():
        raise FileNotFoundError(f"Collocation CSV not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [[float(r["x"]), float(r["y"]), float(r["z"]), float(r["t"])] for r in reader]

    if not rows:
        raise ValueError(f"Collocation CSV is empty: {path}")
    return np.asarray(rows, dtype=np.float64)


def verify_collocation_distribution(points: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Compute per-axis distribution statistics and verify finite coverage."""
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("points must have shape (N, 4) for (x, y, z, t)")
    if not np.all(np.isfinite(points)):
        raise ValueError("Collocation points contain non-finite values.")

    axes = ("x", "y", "z", "t")
    summary: Dict[str, Dict[str, float]] = {}
    for idx, axis in enumerate(axes):
        col = points[:, idx]
        summary[axis] = {
            "count": float(len(col)),
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
        }
    return summary


def plot_collocation_coverage(
    points: np.ndarray,
    output_path: Optional[Union[str, Path]] = None,
    max_plot_points: int = 4000,
) -> Path:
    """Plot 3D spatial point cloud colored by time t and save to PNG."""
    out = Path(output_path) if output_path is not None else _DEFAULT_PLOT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    if len(points) > max_plot_points:
        idx = np.linspace(0, len(points) - 1, max_plot_points, dtype=int)
        sample = points[idx]
    else:
        sample = points

    fig = plt.figure(figsize=(8, 6), dpi=140)
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        sample[:, 0],
        sample[:, 1],
        sample[:, 2],
        c=sample[:, 3],
        cmap="viridis",
        s=4,
        alpha=0.65,
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z span (m)")
    ax.set_title(f"AeroTwin 3D Collocation Coverage ({len(points):,} points)")
    fig.colorbar(scatter, ax=ax, label="Time t (s)", shrink=0.7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    pts = load_collocation_points()
    stats = verify_collocation_distribution(pts)
    plot_file = plot_collocation_coverage(pts)
    print(f"Verified {len(pts):,} collocation points. Plot saved -> {plot_file}")
    for axis_name, axis_stats in stats.items():
        print(f"  {axis_name}: min={axis_stats['min']:.5f}, max={axis_stats['max']:.5f}, mean={axis_stats['mean']:.5f}")
