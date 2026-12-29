from pathlib import Path

import numpy as np
import pandas as pd
import torch


INPUT_COLUMNS = ["x", "y", "z", "t"]

DATASET_TARGETS = {
    "boundary": "T",
    "initial": "T",
    "sensors": "T_measured",
    "validation": "T_true",
}


def _load_csv(path, target_column=None):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)

    required_columns = INPUT_COLUMNS.copy()

    if target_column is not None:
        required_columns.append(target_column)

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {path.name}: {missing_columns}"
        )

    selected_columns = required_columns

    try:
        numeric_df = df[selected_columns].apply(
            pd.to_numeric, errors="raise"
        )
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Non-numeric values found in {path.name}"
        ) from exc

    if numeric_df.empty:
        raise ValueError(f"Dataset is empty: {path.name}")

    if numeric_df.isna().any().any():
        raise ValueError(
            f"Missing values found in {path.name}"
        )

    values = numeric_df.to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError(
            f"Invalid infinite values found in {path.name}"
        )

    inputs = torch.tensor(
        numeric_df[INPUT_COLUMNS].to_numpy(dtype=np.float32),
        dtype=torch.float32
    )

    targets = None

    if target_column is not None:
        targets = torch.tensor(
            numeric_df[[target_column]].to_numpy(dtype=np.float32),
            dtype=torch.float32
        )

    return {
        "inputs": inputs,
        "targets": targets
    }


def load_training_datasets(data_dir):
    data_dir = Path(data_dir)

    return {
        "collocation": _load_csv(
            data_dir / "collocation_points.csv"
        ),
        "boundary": _load_csv(
            data_dir / "boundary_points.csv", "T"
        ),
        "initial": _load_csv(
            data_dir / "initial_condition_points.csv", "T"
        ),
        "sensors": _load_csv(
            data_dir / "sensor_data.csv", "T_measured"
        )
    }


def load_validation_dataset(data_dir):
    data_dir = Path(data_dir)

    return _load_csv(
        data_dir / "validation_grid.csv", "T_true"
    )


def load_v03_training_datasets(
    data_dir=None,
    sensor_file: str = "sensors_30_noise02K.csv",
):
    """Load Dataset v0.3 training splits: collocation, Robin surface, IC, and noisy sensors."""
    base_dir = (
        Path(data_dir)
        if data_dir is not None
        else Path(__file__).resolve().parents[2] / "datasets" / "datasetv03" / "data"
    )

    surface_df = pd.read_csv(base_dir / "surface_points.csv")
    surface_inputs = torch.tensor(
        surface_df[INPUT_COLUMNS].to_numpy(dtype=np.float32), dtype=torch.float32
    )
    surface_normals = torch.tensor(
        surface_df[["nx", "ny", "nz"]].to_numpy(dtype=np.float32), dtype=torch.float32
    )
    surface_h = torch.tensor(
        surface_df[["h"]].to_numpy(dtype=np.float32), dtype=torch.float32
    )
    surface_t_gas = torch.tensor(
        surface_df[["T_gas"]].to_numpy(dtype=np.float32), dtype=torch.float32
    )

    return {
        "collocation": _load_csv(base_dir / "collocation_points.csv"),
        "surface": {
            "inputs": surface_inputs,
            "normals": surface_normals,
            "h": surface_h,
            "T_gas": surface_t_gas,
        },
        "initial": _load_csv(base_dir / "initial_condition_points.csv", "T"),
        "sensors": _load_csv(base_dir / sensor_file, "T_measured"),
    }


def load_v03_validation_dataset(data_dir=None):
    """Load Dataset v0.3 FEM ground-truth validation_nodes.csv (testing only)."""
    base_dir = (
        Path(data_dir)
        if data_dir is not None
        else Path(__file__).resolve().parents[2] / "datasets" / "datasetv03" / "data"
    )
    return _load_csv(base_dir / "validation_nodes.csv", "T_true")
