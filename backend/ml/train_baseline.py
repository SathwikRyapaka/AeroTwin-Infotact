
"""Train a supervised-only neural network baseline using sensor observations."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from backend.data.dataset_loader import (
    load_training_datasets,
    load_validation_dataset,
)
from models.pinn_model import PINN


def set_seed(seed):
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_inputs(inputs, normalization):
    """Normalize x, y, z and t using fixed physical-domain scales."""
    scales = torch.tensor(
        [
            normalization["x_scale"],
            normalization["y_scale"],
            normalization["z_scale"],
            normalization["t_scale"],
        ],
        dtype=inputs.dtype,
        device=inputs.device,
    )

    return inputs / scales


def normalize_temperature(temperature, normalization):
    """Convert temperature in Kelvin to normalized temperature."""
    offset = normalization["T_offset"]
    scale = normalization["T_scale"]

    return (temperature - offset) / scale


def denormalize_temperature(temperature, normalization):
    """Convert normalized temperature back to Kelvin."""
    offset = normalization["T_offset"]
    scale = normalization["T_scale"]

    return temperature * scale + offset


def calculate_metrics(predictions, targets):
    """Calculate MAE, MSE, RMSE and relative L2 error."""
    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    errors = predictions - targets

    mae = torch.mean(torch.abs(errors))
    mse = torch.mean(errors ** 2)
    rmse = torch.sqrt(mse)

    relative_l2 = (
        torch.linalg.vector_norm(errors)
        / torch.linalg.vector_norm(targets).clamp_min(1e-12)
    )

    return {
        "MAE": mae.item(),
        "MSE": mse.item(),
        "RMSE": rmse.item(),
        "Relative_L2": relative_l2.item(),
    }


def evaluate_model(model, inputs, targets, normalization):
    """Evaluate the trained model and calculate normalized and Kelvin metrics."""
    model.eval()

    with torch.no_grad():
        predictions_normalized = model(inputs)

        normalized_metrics = calculate_metrics(
            predictions_normalized,
            targets,
        )

        predictions_kelvin = denormalize_temperature(
            predictions_normalized,
            normalization,
        )

        targets_kelvin = denormalize_temperature(
            targets,
            normalization,
        )

        kelvin_metrics = calculate_metrics(
            predictions_kelvin,
            targets_kelvin,
        )

    return {
        "normalized": normalized_metrics,
        "kelvin": kelvin_metrics,
    }


def train_baseline(
    data_dir=None,
    output_path=None,
    epochs=2000,
    learning_rate=1e-3,
    print_every=200,
):
    """Train using sensors only and evaluate once on the independent grid."""

    project_root = Path(__file__).resolve().parents[2]

    if data_dir is None:
        data_dir = project_root / "backend" / "data"

    if output_path is None:
        output_path = project_root / "results" / "baseline_model.pt"

    data_dir = Path(data_dir)
    output_path = Path(output_path)

    if epochs <= 0:
        raise ValueError("epochs must be greater than zero.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero.")

    if print_every <= 0:
        raise ValueError("print_every must be greater than zero.")

    # Read fixed normalization settings and random seed.
    config_path = data_dir / "config.json"

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    normalization = config["normalisation"]
    seed = config["seed"]

    set_seed(seed)

    # Load sensor training data and independent validation data.
    training_datasets = load_training_datasets(data_dir)
    validation_dataset = load_validation_dataset(data_dir)

    sensor_inputs = training_datasets["sensors"]["inputs"]
    sensor_targets = training_datasets["sensors"]["targets"]

    validation_inputs = validation_dataset["inputs"]
    validation_targets = validation_dataset["targets"]

    # Apply fixed physical-domain normalization.
    sensor_inputs = normalize_inputs(sensor_inputs, normalization)
    sensor_targets = normalize_temperature(
        sensor_targets,
        normalization,
    )

    validation_inputs = normalize_inputs(
        validation_inputs,
        normalization,
    )

    validation_targets = normalize_temperature(
        validation_targets,
        normalization,
    )

    print("Day 6: Supervised-only baseline training")
    print("------------------------------------------")
    print(f"Training sensor rows: {sensor_inputs.shape[0]}")
    print(f"Validation rows: {validation_inputs.shape[0]}")
    print(f"Random seed: {seed}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {learning_rate}")

    # Reuse the existing MLP architecture.
    model = PINN(
        in_features=4,
        hidden_dim=16,
        num_hidden_layers=2,
        out_features=1,
        activation="tanh",
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # Train only on the 400 sensor observations.
    model.train()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        predictions = model(sensor_inputs)
        loss = criterion(predictions, sensor_targets)

        loss.backward()
        optimizer.step()

        if (
            epoch == 1
            or epoch % print_every == 0
            or epoch == epochs
        ):
            print(
                f"Epoch [{epoch}/{epochs}] "
                f"Training MSE: {loss.item():.6f}"
            )

    # Evaluate only after training is complete.
    # Validation data is never used for gradient updates.
    metrics = evaluate_model(
        model,
        validation_inputs,
        validation_targets,
        normalization,
    )

    print("\nValidation metrics")
    print("------------------")

    for metric_name, value in metrics["normalized"].items():
        print(f"{metric_name} (normalized): {value:.6f}")

    for metric_name, value in metrics["kelvin"].items():
        unit = " K" if metric_name in ("MAE", "RMSE") else (
            " K^2" if metric_name == "MSE" else ""
        )
        print(f"{metric_name} (Kelvin): {value:.6f}{unit}")

    # Save the trained model and experiment information.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "in_features": 4,
            "hidden_dim": 16,
            "num_hidden_layers": 2,
            "out_features": 1,
            "activation": "tanh",
        },
        "normalization": normalization,
        "seed": seed,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "training_rows": sensor_inputs.shape[0],
        "validation_rows": validation_inputs.shape[0],
        "metrics": metrics,
    }

    torch.save(checkpoint, output_path)

    print(f"\nModel checkpoint saved to: {output_path}")

    return {
        "model": model,
        "metrics": metrics,
        "checkpoint_path": output_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train a supervised-only neural network baseline."
    )

    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--print-every", type=int, default=200)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()

    train_baseline(
        data_dir=args.data_dir,
        output_path=args.output,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        print_every=args.print_every,
    )


if __name__ == "__main__":
    main()
