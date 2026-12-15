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
