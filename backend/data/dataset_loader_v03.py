"""Isolated dataset and config loader for AeroTwin dataset v0.3.

Supports loading from the isolated extracted directory
(e.g. `C:\\Users\\Aasis\\AeroTwin-data\\datasetv03` or its `data/` subfolder)
without modifying or replacing the v0.1 loader (`backend/data/dataset_loader.py`).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch


INPUT_COLUMNS = ["x", "y", "z", "t"]
SURFACE_NORMAL_COLUMNS = ["nx", "ny", "nz"]
SURFACE_EXTRA_COLUMNS = ["h", "T_gas", "surface_id"]
SENSOR_META_COLUMNS = ["sensor_id", "on_surface"]

DEFAULT_SENSOR_FILE = "sensors_30_noise02K.csv"

_TEMP_SCALING_RE = re.compile(
    r"^\(\s*T\s*-\s*([+-]?\d+(?:\.\d+)?)\s*\)\s*/\s*([+-]?\d+(?:\.\d+)?)\s*$"
)


def resolve_v03_data_dir(path: str | Path) -> Path:
    """Resolve either the datasetv03 root folder or its `data/` subdirectory."""
    root = Path(path)
    if (root / "config.json").exists():
        return root
    nested = root / "data"
    if (nested / "config.json").exists():
        return nested
    raise FileNotFoundError(
        f"Could not locate v0.3 config.json in '{root}' or '{nested}'."
    )


def _parse_temperature_scaling(expr: str) -> Tuple[float, float]:
    """Parse '(T-offset)/scale' strictly via regex (no eval)."""
    match = _TEMP_SCALING_RE.match(expr.strip())
    if not match:
        raise ValueError(
            f"Unsupported temperature scaling expression '{expr}'. "
            "Expected format '(T-offset)/scale'."
        )
    offset = float(match.group(1))
    scale = float(match.group(2))
    if not math.isfinite(offset) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Invalid temperature scaling values parsed from '{expr}'.")
    return offset, scale


def load_v03_config(data_dir: str | Path) -> Dict:
    """Load and validate dataset v0.3 `config.json` with parsed numeric scaling."""
    resolved = resolve_v03_data_dir(data_dir)
    config_path = resolved / "config.json"

    with config_path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    required_top = ("version", "material", "scaling")
    missing_top = [k for k in required_top if k not in cfg]
    if missing_top:
        raise ValueError(f"Missing keys in v0.3 config.json: {missing_top}")

    if str(cfg["version"]) != "0.3":
        raise ValueError(f"Expected dataset version '0.3', got '{cfg['version']}'.")

    mat = cfg["material"]
    for key in ("K0", "K1", "CP0", "CP1", "rho"):
        if key not in mat:
            raise ValueError(f"Missing material parameter '{key}' in config.json.")
        val = float(mat[key])
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid material parameter '{key}'={val}; must be > 0.")

    scaling = dict(cfg["scaling"])
    for key in ("L_ref_m", "t_ref_s", "T"):
        if key not in scaling:
            raise ValueError(f"Missing scaling parameter '{key}' in config.json.")

    t_offset_k, t_ref_k = _parse_temperature_scaling(str(scaling["T"]))
    parsed_scaling = {
        "L_ref_m": float(scaling["L_ref_m"]),
        "t_ref_s": float(scaling["t_ref_s"]),
        "T_ref_K": t_ref_k,
        "T_offset_K": t_offset_k,
        "raw_T": str(scaling["T"]),
        "note": str(scaling.get("note", "")),
    }

    if parsed_scaling["L_ref_m"] <= 0.0 or parsed_scaling["t_ref_s"] <= 0.0:
        raise ValueError("L_ref_m and t_ref_s must be positive.")

    return {
        "version": str(cfg["version"]),
        "pde": cfg.get("pde", ""),
        "robin_bc": cfg.get("robin_bc", ""),
        "material": {k: float(mat[k]) for k in ("K0", "K1", "CP0", "CP1", "rho")},
        "scaling": parsed_scaling,
        "inverse_task": cfg.get("inverse_task", ""),
        "checks": cfg.get("checks", {}),
        "data_dir": str(resolved),
    }


def _read_validated_df(path: Path, required_columns: List[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    try:
        numeric_df = df[required_columns].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Non-numeric values found in {path.name}") from exc

    if numeric_df.empty:
        raise ValueError(f"Dataset is empty: {path.name}")

    if numeric_df.isna().any().any():
        raise ValueError(f"Missing values found in {path.name}")

    values = numeric_df.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid infinite values found in {path.name}")

    return numeric_df


def _to_tensor(df: pd.DataFrame, columns: List[str]) -> torch.Tensor:
    return torch.tensor(
        df[columns].to_numpy(dtype=np.float32),
        dtype=torch.float32,
    )


def load_v03_training_datasets(
    data_dir: str | Path,
    sensor_file: str = DEFAULT_SENSOR_FILE,
) -> Dict[str, Dict[str, Optional[torch.Tensor]]]:
    """Load v0.3 training datasets while preserving surface and sensor metadata."""
    resolved = resolve_v03_data_dir(data_dir)

    coll_df = _read_validated_df(resolved / "collocation_points.csv", INPUT_COLUMNS)

    ic_df = _read_validated_df(
        resolved / "initial_condition_points.csv",
        INPUT_COLUMNS + ["T"],
    )

    surf_cols = INPUT_COLUMNS + SURFACE_NORMAL_COLUMNS + SURFACE_EXTRA_COLUMNS
    surf_df = _read_validated_df(resolved / "surface_points.csv", surf_cols)
    normals = _to_tensor(surf_df, SURFACE_NORMAL_COLUMNS)
    normal_norms = torch.linalg.vector_norm(normals, ord=2, dim=1)
    if not torch.allclose(
        normal_norms,
        torch.ones_like(normal_norms),
        rtol=1e-4,
        atol=1e-4,
    ):
        raise ValueError("surface_points.csv contains non-unit normal vectors.")

    h_tensor = _to_tensor(surf_df, ["h"])
    if (h_tensor < 0).any():
        raise ValueError("surface_points.csv contains negative h values.")

    sensor_path = resolved / sensor_file
    sensor_cols = INPUT_COLUMNS + ["T_measured"] + SENSOR_META_COLUMNS
    sensor_df = _read_validated_df(sensor_path, sensor_cols)

    return {
        "collocation": {
            "inputs": _to_tensor(coll_df, INPUT_COLUMNS),
            "targets": None,
        },
        "surface": {
            "inputs": _to_tensor(surf_df, INPUT_COLUMNS),
            "targets": None,
            "normals": normals,
            "h": h_tensor,
            "T_gas": _to_tensor(surf_df, ["T_gas"]),
            "surface_id": torch.tensor(
                surf_df[["surface_id"]].to_numpy(dtype=np.int64),
                dtype=torch.int64,
            ),
        },
        "initial": {
            "inputs": _to_tensor(ic_df, INPUT_COLUMNS),
            "targets": _to_tensor(ic_df, ["T"]),
        },
        "sensors": {
            "inputs": _to_tensor(sensor_df, INPUT_COLUMNS),
            "targets": _to_tensor(sensor_df, ["T_measured"]),
            "sensor_id": torch.tensor(
                sensor_df[["sensor_id"]].to_numpy(dtype=np.int64),
                dtype=torch.int64,
            ),
            "on_surface": torch.tensor(
                sensor_df[["on_surface"]].to_numpy(dtype=np.int64),
                dtype=torch.int64,
            ),
        },
    }


def load_v03_validation_dataset(
    data_dir: str | Path,
) -> Dict[str, torch.Tensor]:
    """Load `validation_nodes.csv` strictly separately for post-training evaluation."""
    resolved = resolve_v03_data_dir(data_dir)
    val_df = _read_validated_df(
        resolved / "validation_nodes.csv",
        INPUT_COLUMNS + ["T_true"],
    )
    return {
        "inputs": _to_tensor(val_df, INPUT_COLUMNS),
        "targets": _to_tensor(val_df, ["T_true"]),
    }


def load_v03_surface_mask(
    data_dir: str | Path,
    validation_inputs: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Build a boolean mask identifying surface nodes in validation data.

    Uses nearest-neighbour matching against mesh viewer vertices with a
    tolerance of 1e-6 metres. Returns None if the viewer JSON is absent.
    """
    resolved = resolve_v03_data_dir(data_dir)
    viewer_path = resolved / "mesh_surface_viewer.json"
    if not viewer_path.exists():
        return None

    with viewer_path.open("r", encoding="utf-8") as handle:
        viewer = json.load(handle)

    if "vertices" not in viewer:
        return None

    viewer_xyz = np.asarray(viewer["vertices"], dtype=np.float64)

    xyz = validation_inputs[:, :3].detach().cpu().numpy()
    xyz = xyz.astype(np.float64, copy=False)

    unique_xyz, inverse = np.unique(
        xyz, axis=0, return_inverse=True
    )

    tolerance_squared = 1e-12
    chunk_size = 256
    unique_mask = np.zeros(len(unique_xyz), dtype=bool)

    for start in range(0, len(unique_xyz), chunk_size):
        end = min(start + chunk_size, len(unique_xyz))

        differences = (
            unique_xyz[start:end, None, :]
            - viewer_xyz[None, :, :]
        )

        distances_squared = np.sum(differences ** 2, axis=2)

        unique_mask[start:end] = np.any(
            distances_squared <= tolerance_squared,
            axis=1,
        )

    mask = unique_mask[inverse]

    return torch.tensor(
        mask,
        dtype=torch.bool,
        device=validation_inputs.device,
    )
