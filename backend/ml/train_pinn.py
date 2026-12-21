
"""
AeroTwin-Infotact: Physics-Informed Neural Network Training

Uses:
    - Existing PyTorch PINN architecture
    - Existing composite PINN losses
    - Existing dataset loader
    - Normalized anisotropic heat equation
    - Independent validation dataset

Run from the project root:
    python backend/ml/train_pinn.py
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

# Resolve project root so imports work when executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.pinn_model import PINN
from models.losses import compute_composite_loss

from backend.data.dataset_loader import (
    load_training_datasets,
    load_validation_dataset,
)


def set_seed(seed):
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(config_path):
    """Load project configuration."""
    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    required = ["physical", "normalisation", "suggested_pinn"]

    for key in required:
        if key not in config:
            raise ValueError(f"Missing configuration section: {key}")

    return config


def calculate_normalized_alpha(config):
    """
    Calculate normalized anisotropic PDE coefficients.

    The composite loss differentiates with respect to normalized
    coordinates, so these coefficients must be normalized exactly once.
    """
    alpha = config["physical"]["alpha"]
    normalization = config["normalisation"]

    x_scale = normalization["x_scale"]
    y_scale = normalization["y_scale"]
    z_scale = normalization["z_scale"]
    t_scale = normalization["t_scale"]

    if min(x_scale, y_scale, z_scale, t_scale) <= 0:
        raise ValueError("Normalization scales must be positive.")

    alpha_x = alpha * t_scale / (x_scale ** 2)
    alpha_y = alpha * t_scale / (y_scale ** 2)
    alpha_z = alpha * t_scale / (z_scale ** 2)

    return alpha_x, alpha_y, alpha_z


def sample_dataset(group, batch_size):
    """
    Randomly sample a batch from one dataset group.

    Sampling is with replacement to keep CPU training manageable.
    """
    inputs = group["inputs"]
    targets = group["targets"]

    if batch_size is None or batch_size >= len(inputs):
        return {
            "inputs": inputs,
            "targets": targets,
        }

    indices = torch.randint(
        low=0,
        high=len(inputs),
        size=(batch_size,),
    )

    return {
        "inputs": inputs[indices],
        "targets": (
            targets[indices] if targets is not None else None
        ),
    }


def create_training_batch(datasets, args):
    """Create batches for all four composite loss components."""
    return {
        "collocation": sample_dataset(
            datasets["collocation"],
            args.collocation_batch_size,
        ),
        "boundary": sample_dataset(
            datasets["boundary"],
            args.boundary_batch_size,
        ),
        "initial": sample_dataset(
            datasets["initial"],
            args.initial_batch_size,
        ),
        "sensors": sample_dataset(
            datasets["sensors"],
            args.sensor_batch_size,
        ),
    }


def normalize_validation_inputs(inputs, normalization):
    """Normalize physical validation coordinates."""
    normalized = inputs.clone()

    normalized[:, 0] /= normalization["x_scale"]
    normalized[:, 1] /= normalization["y_scale"]
    normalized[:, 2] /= normalization["z_scale"]
    normalized[:, 3] /= normalization["t_scale"]

    return normalized


def calculate_metrics(model, validation, normalization, device):
    """
    Evaluate the trained model on the independent validation grid.

    Predictions and targets are converted back to Kelvin before
    calculating the metrics.
    """
    model.eval()

    inputs = validation["inputs"].to(device)
    targets = validation["targets"].to(device)

    predicted_batches = []

    # Ordinary prediction does not require autograd.
    with torch.no_grad():
        for start in range(0, len(inputs), 8192):
            batch = inputs[start:start + 8192]

            normalized_inputs = normalize_validation_inputs(
                batch, normalization
            )

            predictions = model(normalized_inputs)

            predicted_batches.append(predictions)

    predictions_normalized = torch.cat(predicted_batches, dim=0)

    # Convert normalized temperature predictions to Kelvin.
    predictions = (
        predictions_normalized * normalization["T_scale"]
        + normalization["T_offset"]
    )

    errors = predictions - targets

    mae = torch.mean(torch.abs(errors)).item()
    mse = torch.mean(errors ** 2).item()
    rmse = np.sqrt(mse)

    relative_l2 = (
        torch.linalg.vector_norm(errors)
        / torch.linalg.vector_norm(targets).clamp_min(1e-12)
    ).item()

    return {
        "MAE_K": mae,
        "MSE_K2": mse,
        "RMSE_K": float(rmse),
        "Relative_L2": relative_l2,
    }


def save_training_history(history, output_path):
    """Save every epoch's individual and total losses."""
    if not history:
        return

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )
        writer.writeheader()
        writer.writerows(history)


def train(args):
    """Execute complete PINN training and validation."""

    device = torch.device("cpu")

    # ---------------------------------------------------------
    # 1. Configuration and reproducibility
    # ---------------------------------------------------------
    config_path = PROJECT_ROOT / "backend" / "data" / "config.json"

    config = load_config(config_path)

    seed = config["seed"]
    set_seed(seed)

    normalization = config["normalisation"]

    # ---------------------------------------------------------
    # 2. Load physical datasets
    # ---------------------------------------------------------
    data_dir = PROJECT_ROOT / args.data_dir

    print("\n========== LOADING DATASETS ==========")

    datasets = load_training_datasets(data_dir)
    validation = load_validation_dataset(data_dir)

    for name, group in datasets.items():
        print(
            f"{name}: inputs={tuple(group['inputs'].shape)}, "
            f"targets="
            f"{None if group['targets'] is None else tuple(group['targets'].shape)}"
        )

    print(
        f"validation: inputs={tuple(validation['inputs'].shape)}, "
        f"targets={tuple(validation['targets'].shape)}"
    )

    # ---------------------------------------------------------
    # 3. Calculate normalized PDE coefficients ONCE
    # ---------------------------------------------------------
    alpha_x, alpha_y, alpha_z = calculate_normalized_alpha(config)

    print("\n========== NORMALIZED PDE COEFFICIENTS ==========")
    print(f"alpha_x = {alpha_x:.10f}")
    print(f"alpha_y = {alpha_y:.10f}")
    print(f"alpha_z = {alpha_z:.10f}")

    # ---------------------------------------------------------
    # 4. Configure model
    # ---------------------------------------------------------
    suggested = config["suggested_pinn"]

    hidden_layers = suggested["hidden_layers"]

    if not hidden_layers or len(set(hidden_layers)) != 1:
        raise ValueError(
            "This PINN implementation requires equal hidden dimensions."
        )

    model_config = {
        "in_features": 4,
        "hidden_dim": args.hidden_dim or hidden_layers[0],
        "num_hidden_layers": args.hidden_layers or len(hidden_layers),
        "out_features": 1,
        "activation": suggested["activation"],
    }

    model = PINN(**model_config).to(device)

    print("\n========== MODEL ==========")
    print(model)
    print(f"Device: {device}")

    # ---------------------------------------------------------
    # 5. Configure composite loss weights
    # ---------------------------------------------------------
    configured_weights = suggested["loss_weights"]

    weights = {
        "data": configured_weights["data"],
        "pde": configured_weights["pde"],
        "boundary": configured_weights["bc"],
        "initial": configured_weights["ic"],
    }

    print("\n========== LOSS WEIGHTS ==========")
    print(weights)

    # ---------------------------------------------------------
    # 6. Adam optimizer
    # ---------------------------------------------------------
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    history = []

    print("\n========== STARTING PINN TRAINING ==========")

    # ---------------------------------------------------------
    # 7. Training loop
    # ---------------------------------------------------------
    for epoch in range(1, args.epochs + 1):

        model.train()
        optimizer.zero_grad(set_to_none=True)

        # Sample all four dataset groups.
        training_batch = create_training_batch(datasets, args)

        # Calculate data, PDE, boundary and initial losses.
        loss_components = compute_composite_loss(
            model=model,
            datasets=training_batch,
            alpha_x=alpha_x,
            alpha_y=alpha_y,
            alpha_z=alpha_z,
            normalization=normalization,
            weights=weights,
        )

        total_loss = loss_components["total"]

        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"Non-finite total loss at epoch {epoch}"
            )

        # Backpropagation: do not detach the computation graph.
        total_loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=args.grad_clip,
            )

        optimizer.step()

        # Record every epoch.
        epoch_record = {
            "epoch": epoch,
            "total": total_loss.item(),
            "data": loss_components["data"].item(),
            "pde": loss_components["pde"].item(),
            "boundary": loss_components["boundary"].item(),
            "initial": loss_components["initial"].item(),
        }

        history.append(epoch_record)

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"Epoch [{epoch}/{args.epochs}] "
                f"Total: {epoch_record['total']:.6f} | "
                f"Data: {epoch_record['data']:.6f} | "
                f"PDE: {epoch_record['pde']:.6f} | "
                f"Boundary: {epoch_record['boundary']:.6f} | "
                f"Initial: {epoch_record['initial']:.6f}"
            )

    # ---------------------------------------------------------
    # 8. Independent validation
    # ---------------------------------------------------------
    print("\n========== VALIDATION ==========")

    metrics = calculate_metrics(
        model,
        validation,
        normalization,
        device,
    )

    for metric, value in metrics.items():
        print(f"{metric}: {value:.8f}")

    # ---------------------------------------------------------
    # 9. Save outputs
    # ---------------------------------------------------------
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "normalization": normalization,
        "seed": seed,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "training_rows": {
            name: len(group["inputs"])
            for name, group in datasets.items()
        },
        "validation_rows": len(validation["inputs"]),
        "metrics": metrics,
        "loss_weights": weights,
        "normalized_alpha": {
            "alpha_x": alpha_x,
            "alpha_y": alpha_y,
            "alpha_z": alpha_z,
        },
    }

    checkpoint_path = output_dir / "pinn_model.pt"

    torch.save(checkpoint, checkpoint_path)

    history_path = output_dir / "pinn_training_history.csv"
    save_training_history(history, history_path)

    metrics_path = output_dir / "pinn_training_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "model_config": model_config,
                "metrics": metrics,
                "normalized_alpha": {
                    "alpha_x": alpha_x,
                    "alpha_y": alpha_y,
                    "alpha_z": alpha_z,
                },
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "seed": seed,
            },
            file,
            indent=4,
        )

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training history: {history_path}")
    print(f"Metrics: {metrics_path}")


def parse_arguments():
    """Parse command-line training options."""
    parser = argparse.ArgumentParser(
        description="Train AeroTwin Physics-Informed Neural Network."
    )

    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)

    parser.add_argument("--collocation-batch-size", type=int, default=512)
    parser.add_argument("--boundary-batch-size", type=int, default=512)
    parser.add_argument("--initial-batch-size", type=int, default=512)
    parser.add_argument("--sensor-batch-size", type=int, default=128)

    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--hidden-layers", type=int, default=None)

    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)

    parser.add_argument("--data-dir", default="backend/data")
    parser.add_argument("--output-dir", default="results")

    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be positive.")

    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")

    for name in (
        "collocation_batch_size",
        "boundary_batch_size",
        "initial_batch_size",
        "sensor_batch_size",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive.")

    if args.hidden_dim is not None and args.hidden_dim <= 0:
        parser.error("--hidden-dim must be positive.")

    if args.hidden_layers is not None and args.hidden_layers <= 0:
        parser.error("--hidden-layers must be positive.")

    if args.log_every <= 0:
        parser.error("--log-every must be positive.")

    if args.grad_clip < 0:
        parser.error("--grad-clip cannot be negative.")

    return args


if __name__ == "__main__":
    arguments = parse_arguments()
    train(arguments)
