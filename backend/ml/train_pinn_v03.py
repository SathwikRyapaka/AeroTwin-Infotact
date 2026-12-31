"""Isolated PyTorch PINN training entry point for AeroTwin dataset v0.3.

Implements:
    - Temperature-dependent Inconel 718-like linear fits (approximate prototype):
        k(T)  = K0  + K1  * (T - T_offset)
        cp(T) = CP0 + CP1 * (T - T_offset)
    - Isotropic nondimensional scaling (common L_ref on x, y, z)
    - Strong-form nonlinear PDE including the required K1 * |grad T|^2 term
    - Tensor-compatible Robin convection boundary condition using outward unit normals
    - Forward mode (fixed K0, K1) and inverse mode (trainable K0, K1 shared in PDE & BC)
    - Separate Adam parameter groups & gradient clipping for network vs physics params
    - Optional L-BFGS fine-tuning on a fixed batch
    - Versioned checkpoint schema (`pinn-v0.3`) isolated from all v0.1 artifacts

Existing v0.1 files (`backend/ml/train_pinn.py`, `backend/ml/train_baseline.py`,
`models/losses.py`, `models/boundary.py`, `models/derivatives.py`) remain untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.dataset_loader_v03 import (
    DEFAULT_SENSOR_FILE,
    load_v03_config,
    load_v03_surface_mask,
    load_v03_training_datasets,
    load_v03_validation_dataset,
)
from models.losses_v03 import (
    ConductivityParameters,
    DEFAULT_WEIGHTS_V03,
    compute_composite_loss_v03,
    denormalize_temperature_v03,
    normalize_inputs_v03,
)
from models.pinn_model import PINN


DEFAULT_DATA_DIR_V03 = r"C:\Users\Aasis\AeroTwin-data\datasetv03"
DEFAULT_OUTPUT_DIR_V03 = PROJECT_ROOT / "results" / "pinn_v03"

PROTECTED_PATHS = (
    PROJECT_ROOT / "results" / "baseline_model.pt",
    PROJECT_ROOT / "results" / "pinn_smoke_test",
    PROJECT_ROOT / "results" / "pinn_trial_100",
)

PROVENANCE_NOTE = (
    "Assumption-based nonlinear prototype (unverified linear fits for K0, K1, CP0, CP1; "
    "peak validation temperature ~1175.5 K exceeds ~970 K Inconel 718 service limit)."
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
def resolve_device(requested_device: str) -> torch.device:
    """Resolve automatic or explicitly requested PyTorch device."""

    if requested_device == "auto":
        selected = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        selected = torch.device(requested_device)

    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device '{requested_device}' was requested, "
            "but CUDA is unavailable in this PyTorch environment."
        )

    if selected.type == "cuda" and selected.index is not None:
        if selected.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {selected.index} is unavailable."
            )

    return selected

def _assert_output_dir_safe(output_dir: Path) -> None:
    resolved = output_dir.resolve()
    for protected in PROTECTED_PATHS:
        prot_res = protected.resolve()
        if resolved == prot_res or prot_res in resolved.parents:
            raise ValueError(
                f"Refusing to write v0.3 outputs into protected v0.1 path: {resolved}"
            )
    if resolved == (PROJECT_ROOT / "results").resolve():
        raise ValueError(
            "Refusing to write v0.3 outputs directly into top-level results/ directory; "
            "use a dedicated subdirectory such as results/pinn_v03."
        )


def sample_group_preserving_metadata(
    group: Mapping[str, Optional[torch.Tensor]],
    batch_size: Optional[int],
    device: torch.device,
) -> Dict[str, Optional[torch.Tensor]]:
    """Sample a group dict using ONE shared index tensor so all metadata stays aligned."""
    inputs = group["inputs"]
    if inputs is None:
        raise ValueError("Group 'inputs' cannot be None.")

    n_rows = inputs.shape[0]
    if batch_size is None or batch_size >= n_rows:
        return {
            key: (val.to(device) if isinstance(val, torch.Tensor) else val)
            for key, val in group.items()
        }

    indices = torch.randint(low=0, high=n_rows, size=(batch_size,))
    sampled: Dict[str, Optional[torch.Tensor]] = {}
    for key, val in group.items():
        if isinstance(val, torch.Tensor):
            sampled[key] = val[indices].to(device)
        else:
            sampled[key] = val
    return sampled


def create_training_batch_v03(
    datasets: Mapping[str, Mapping[str, Optional[torch.Tensor]]],
    collocation_batch_size: Optional[int],
    surface_batch_size: Optional[int],
    initial_batch_size: Optional[int],
    sensor_batch_size: Optional[int],
    device: torch.device,
) -> Dict[str, Dict[str, Optional[torch.Tensor]]]:
    """Create aligned batches for all four v0.3 dataset groups."""
    return {
        "collocation": sample_group_preserving_metadata(
            datasets["collocation"], collocation_batch_size, device
        ),
        "surface": sample_group_preserving_metadata(
            datasets["surface"], surface_batch_size, device
        ),
        "initial": sample_group_preserving_metadata(
            datasets["initial"], initial_batch_size, device
        ),
        "sensors": sample_group_preserving_metadata(
            datasets["sensors"], sensor_batch_size, device
        ),
    }


def _compute_error_metrics(
    predictions_k: torch.Tensor,
    targets_k: torch.Tensor,
) -> Dict[str, float]:
    errors = predictions_k - targets_k
    mae = torch.mean(torch.abs(errors)).item()
    mse = torch.mean(errors ** 2).item()
    rmse = float(np.sqrt(mse))
    rel_l2 = (
        torch.linalg.vector_norm(errors)
        / torch.linalg.vector_norm(targets_k).clamp_min(1e-12)
    ).item()
    return {
        "MAE_K": mae,
        "MSE_K2": mse,
        "RMSE_K": rmse,
        "Relative_L2": rel_l2,
        "count": int(targets_k.shape[0]),
    }


def evaluate_v03(
    model: PINN,
    validation: Mapping[str, torch.Tensor],
    scaling: Mapping[str, float],
    device: torch.device,
    surface_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 16384,
) -> Dict[str, object]:
    """Evaluate strictly under torch.no_grad(); never clamps T_true or predictions."""
    model.eval()
    inputs = validation["inputs"].to(device)
    targets_k = validation["targets"].to(device)

    preds_nd_chunks = []
    with torch.no_grad():
        for start in range(0, inputs.shape[0], chunk_size):
            batch = inputs[start:start + chunk_size]
            batch_nd = normalize_inputs_v03(batch, scaling)
            preds_nd_chunks.append(model(batch_nd))

    preds_nd = torch.cat(preds_nd_chunks, dim=0)
    preds_k = denormalize_temperature_v03(preds_nd, scaling)

    overall = _compute_error_metrics(preds_k, targets_k)

    by_time: Dict[str, Dict[str, float]] = {}
    times_col = inputs[:, 3]
    for target_t in (1.0, 2.0, 5.0, 10.0):
        mask = torch.isclose(times_col, times_col.new_tensor(target_t), atol=1e-6)
        if mask.any():
            by_time[f"{target_t:g}s"] = _compute_error_metrics(preds_k[mask], targets_k[mask])

    surface_metrics: Optional[Dict[str, float]] = None
    if surface_mask is not None:
        sm = surface_mask.to(device)
        if sm.any():
            surface_metrics = _compute_error_metrics(preds_k[sm], targets_k[sm])

    return {
        "overall": overall,
        "by_time": by_time,
        "surface_only": surface_metrics,
        "T_true_below_300K_count": int((targets_k < 300.0).sum().item()),
        "T_true_min_K": float(targets_k.min().item()),
        "T_true_max_K": float(targets_k.max().item()),
        "T_pred_min_K": float(preds_k.min().item()),
        "T_pred_max_K": float(preds_k.max().item()),
    }


def save_history_csv(history: list[Dict[str, float]], path: Path) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def train_v03(args: argparse.Namespace) -> Dict[str, object]:
    """Run v0.3 PINN training and save versioned artifacts to an isolated directory."""
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    _assert_output_dir_safe(output_dir)

    device = resolve_device(args.device)

    print(f"Selected training device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    print("Training precision: float32")
    config = load_v03_config(args.data_dir)
    scaling = config["scaling"]
    mat_ref = config["material"]

    set_seed(args.seed)

    datasets = load_v03_training_datasets(args.data_dir, sensor_file=args.sensor_file)
    validation = load_v03_validation_dataset(args.data_dir)
    surface_mask = load_v03_surface_mask(args.data_dir, validation["inputs"])

    model_config = {
        "in_features": 4,
        "hidden_dim": args.hidden_dim,
        "num_hidden_layers": args.hidden_layers,
        "out_features": 1,
        "activation": args.activation,
    }
    model = PINN(**model_config).to(device)

    is_inverse = args.mode == "inverse"
    k0_init = float(args.k0_init if args.k0_init is not None else mat_ref["K0"])
    k1_init = float(args.k1_init if args.k1_init is not None else mat_ref["K1"])

    physics_params = ConductivityParameters(
        k0_init=k0_init,
        k1_init=k1_init,
        trainable_k0=is_inverse,
        trainable_k1=is_inverse,
    ).to(device)

    weights = {
        "data": float(args.w_data),
        "pde": float(args.w_pde),
        "boundary": float(args.w_boundary),
        "initial": float(args.w_initial),
    }

    net_params = list(model.parameters())
    phys_params = [p for p in physics_params.parameters() if p.requires_grad]

    param_groups = [{"params": net_params, "lr": args.lr}]
    if phys_params:
        param_groups.append({"params": phys_params, "lr": args.lr_phys})

    optimizer = torch.optim.Adam(param_groups)
    k0_ref = float(mat_ref["K0"])
    cp0 = float(mat_ref["CP0"])
    cp1 = float(mat_ref["CP1"])
    rho = float(mat_ref["rho"])

    history: list[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        physics_params.train()
        optimizer.zero_grad(set_to_none=True)

        batch = create_training_batch_v03(
            datasets=datasets,
            collocation_batch_size=args.collocation_batch_size,
            surface_batch_size=args.surface_batch_size,
            initial_batch_size=args.initial_batch_size,
            sensor_batch_size=args.sensor_batch_size,
            device=device,
        )

        k0_cur, k1_cur = physics_params()
        losses = compute_composite_loss_v03(
            model=model,
            datasets=batch,
            k0=k0_cur,
            k1=k1_cur,
            cp0=cp0,
            cp1=cp1,
            rho=rho,
            scaling=scaling,
            k0_ref=k0_ref,
            weights=weights,
        )

        total_loss = losses["total"]
        if not torch.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite total loss at epoch {epoch}.")

        total_loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net_params, max_norm=args.grad_clip)
        if phys_params and args.grad_clip_phys > 0:
            torch.nn.utils.clip_grad_norm_(phys_params, max_norm=args.grad_clip_phys)

        optimizer.step()

        k0_after, k1_after = physics_params()
        record = {
            "epoch": epoch,
            "total": float(total_loss.item()),
            "data": float(losses["data"].item()),
            "pde": float(losses["pde"].item()),
            "boundary": float(losses["boundary"].item()),
            "initial": float(losses["initial"].item()),
            "k0_hat": float(k0_after.item()),
            "k1_hat": float(k1_after.item()),
        }
        history.append(record)

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"Epoch [{epoch}/{args.epochs}] "
                f"Total: {record['total']:.6f} | Data: {record['data']:.6f} | "
                f"PDE: {record['pde']:.6f} | BC: {record['boundary']:.6f} | "
                f"IC: {record['initial']:.6f} | K0: {record['k0_hat']:.4f} | "
                f"K1: {record['k1_hat']:.5f}"
            )

    if args.lbfgs_steps > 0:
        fixed_batch = create_training_batch_v03(
            datasets=datasets,
            collocation_batch_size=args.collocation_batch_size,
            surface_batch_size=args.surface_batch_size,
            initial_batch_size=args.initial_batch_size,
            sensor_batch_size=args.sensor_batch_size,
            device=device,
        )
        lbfgs_params = net_params + phys_params
        lbfgs = torch.optim.LBFGS(
            lbfgs_params,
            lr=1.0,
            max_iter=args.lbfgs_steps,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            k0_c, k1_c = physics_params()
            c_losses = compute_composite_loss_v03(
                model=model,
                datasets=fixed_batch,
                k0=k0_c,
                k1=k1_c,
                cp0=cp0,
                cp1=cp1,
                rho=rho,
                scaling=scaling,
                k0_ref=k0_ref,
                weights=weights,
            )
            c_total = c_losses["total"]
            c_total.backward()
            return c_total

        lbfgs.step(closure)

    metrics = evaluate_v03(
        model=model,
        validation=validation,
        scaling=scaling,
        device=device,
        surface_mask=surface_mask,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    k0_final, k1_final = physics_params()

    checkpoint = {
        "schema_version": "pinn-v0.3",
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "physics_state_dict": physics_params.state_dict(),
        "k0_hat": float(k0_final.item()),
        "k1_hat": float(k1_final.item()),
        "k0_init": k0_init,
        "k1_init": k1_init,
        "scaling": scaling,
        "material_reference": mat_ref,
        "mode": args.mode,
        "sensor_file": args.sensor_file,
        "loss_weights": weights,
        "training_rows": {k: int(v["inputs"].shape[0]) for k, v in datasets.items()},
        "validation_rows": int(validation["inputs"].shape[0]),
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "lr_phys": args.lr_phys if is_inverse else None,
        "grad_clip": args.grad_clip,
        "grad_clip_phys": args.grad_clip_phys if is_inverse else None,
        "lbfgs_steps": args.lbfgs_steps,
        "metrics": metrics,
        "provenance_note": PROVENANCE_NOTE,
    }

    checkpoint_path = output_dir / "pinn_v03_model.pt"
    history_path = output_dir / "pinn_v03_training_history.csv"
    metrics_path = output_dir / "pinn_v03_metrics.json"

    torch.save(checkpoint, checkpoint_path)
    save_history_csv(history, history_path)

    metrics_payload = {
        "schema_version": "pinn-v0.3",
        "mode": args.mode,
        "sensor_file": args.sensor_file,
        "model_config": model_config,
        "scaling": scaling,
        "material_reference": mat_ref,
        "k0_init": k0_init,
        "k1_init": k1_init,
        "k0_hat": float(k0_final.item()),
        "k1_hat": float(k1_final.item()),
        "loss_weights": weights,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "lr_phys": args.lr_phys if is_inverse else None,
        "lbfgs_steps": args.lbfgs_steps,
        "metrics": metrics,
        "provenance_note": PROVENANCE_NOTE,
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    return {
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
        "metrics_path": str(metrics_path),
        "metrics": metrics,
        "k0_hat": float(k0_final.item()),
        "k1_hat": float(k1_final.item()),
    }


def parse_arguments(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train AeroTwin v0.3 PINN (isolated from v0.1 pipeline)."
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR_V03)
    parser.add_argument("--sensor-file", default=DEFAULT_SENSOR_FILE)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR_V03))

    parser.add_argument("--mode", choices=("forward", "inverse"), default="forward")
    parser.add_argument("--k0-init", type=float, default=None)
    parser.add_argument("--k1-init", type=float, default=None)

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--activation", choices=("tanh", "sin"), default="tanh")

    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-phys", type=float, default=1e-2)
    parser.add_argument("--lbfgs-steps", type=int, default=0)

    parser.add_argument("--collocation-batch-size", type=int, default=512)
    parser.add_argument("--surface-batch-size", type=int, default=512)
    parser.add_argument("--initial-batch-size", type=int, default=512)
    parser.add_argument("--sensor-batch-size", type=int, default=128)

    parser.add_argument("--w-data", type=float, default=DEFAULT_WEIGHTS_V03["data"])
    parser.add_argument("--w-pde", type=float, default=DEFAULT_WEIGHTS_V03["pde"])
    parser.add_argument("--w-boundary", type=float, default=DEFAULT_WEIGHTS_V03["boundary"])
    parser.add_argument("--w-initial", type=float, default=DEFAULT_WEIGHTS_V03["initial"])

    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-clip-phys", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="auto",
        help="Training device: auto, cpu, cuda, or an explicit CUDA device."
    )

    args = parser.parse_args(argv)

    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    if args.lr <= 0 or args.lr_phys <= 0:
        parser.error("--lr and --lr-phys must be positive.")
    if args.lbfgs_steps < 0:
        parser.error("--lbfgs-steps cannot be negative.")
    if args.hidden_dim <= 0 or args.hidden_layers <= 0:
        parser.error("--hidden-dim and --hidden-layers must be positive.")
    if args.grad_clip < 0 or args.grad_clip_phys < 0:
        parser.error("Gradient clip values cannot be negative.")
    if args.log_every <= 0:
        parser.error("--log-every must be positive.")

    return args


if __name__ == "__main__":
    train_v03(parse_arguments())
