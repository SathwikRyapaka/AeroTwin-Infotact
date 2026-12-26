"""Inverse PINN training script for AeroTwin dataset v0.3 (K0, K1 discovery)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.dataset_loader_v03 import (
    load_v03_config,
    load_v03_training_datasets,
)
from backend.ml.models.inverse_pinn import (
    DEFAULT_K0_INIT,
    DEFAULT_K1_INIT,
    InversePINN,
)
from models.losses_v03 import compute_composite_loss_v03

DEFAULT_DATA_DIR = Path(r"C:\Users\Aasis\AeroTwin-data\datasetv03\data")
DEFAULT_SENSOR_FILE = "sensors_30_noise02K.csv"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _assert_output_dir_safe(output_dir: Path) -> None:
    norm = str(output_dir).replace("\\", "/").lower()
    if "pinn_v03_full_inverse" in norm:
        raise ValueError(
            "Refusing to write into protected directory 'results/pinn_v03_full_inverse/'."
        )


def _to_device_datasets(
    datasets: Mapping[str, Mapping[str, Optional[torch.Tensor]]],
    device: torch.device,
) -> Dict[str, Dict[str, Optional[torch.Tensor]]]:
    moved: Dict[str, Dict[str, Optional[torch.Tensor]]] = {}
    for group, fields in datasets.items():
        moved[group] = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in fields.items()
        }
    return moved


def _sample_batch(
    datasets: Mapping[str, Mapping[str, Optional[torch.Tensor]]],
    max_points: Optional[int],
) -> Dict[str, Dict[str, Optional[torch.Tensor]]]:
    if max_points is None or max_points <= 0:
        return {g: dict(fields) for g, fields in datasets.items()}

    batch: Dict[str, Dict[str, Optional[torch.Tensor]]] = {}
    for group, fields in datasets.items():
        inputs = fields.get("inputs")
        if not isinstance(inputs, torch.Tensor) or inputs.shape[0] <= max_points:
            batch[group] = dict(fields)
            continue

        n_rows = inputs.shape[0]
        idx = torch.randperm(n_rows, device=inputs.device)[:max_points]
        batch[group] = {
            k: (
                v[idx]
                if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == n_rows
                else v
            )
            for k, v in fields.items()
        }
    return batch


def run_inverse_training(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    sensor_file: str = DEFAULT_SENSOR_FILE,
    k0_init: Optional[float] = None,
    k1_init: Optional[float] = None,
    k0_true: Optional[float] = None,
    k1_true: Optional[float] = None,
    hidden_dim: int = 128,
    num_hidden_layers: int = 4,
    activation: str = "tanh",
    epochs: int = 200,
    batch_size: Optional[int] = 1024,
    lr: float = 1e-3,
    lr_phys: float = 1e-2,
    grad_clip: float = 1.0,
    grad_clip_phys: float = 1.0,
    init_checkpoint: Optional[Path] = None,
    output_dir: Path = Path("results/pinn_v03_inverse_run"),
    seed: int = 42,
    weights: Optional[Mapping[str, float]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    _assert_output_dir_safe(out_dir)

    set_seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_v03_config(data_dir)
    scaling = dict(cfg["scaling"])
    mat_ref = dict(cfg["material"])
    cp0 = float(mat_ref["CP0"])
    cp1 = float(mat_ref["CP1"])
    rho = float(mat_ref["rho"])
    k0_ref = float(mat_ref["K0"])

    k0_start = float(k0_init if k0_init is not None else mat_ref["K0"])
    k1_start = float(k1_init if k1_init is not None else mat_ref["K1"])
    k0_target = float(k0_true if k0_true is not None else mat_ref["K0"])
    k1_target = float(k1_true if k1_true is not None else mat_ref["K1"])

    raw_datasets = load_v03_training_datasets(data_dir, sensor_file=sensor_file)
    datasets = _to_device_datasets(raw_datasets, dev)

    if init_checkpoint is not None:
        ckpt = torch.load(init_checkpoint, map_location=dev)
        model = InversePINN.from_checkpoint_dict(
            ckpt, trainable_k0=True, trainable_k1=True
        ).to(dev)
    else:
        model = InversePINN(
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            k0_init=k0_start,
            k1_init=k1_start,
            trainable_k0=True,
            trainable_k1=True,
        ).to(dev)

    optimizer = torch.optim.Adam(model.parameter_groups(lr=lr, lr_phys=lr_phys))

    history: List[Dict[str, object]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        batch = _sample_batch(datasets, batch_size)
        k0_cur, k1_cur = model.get_conductivity()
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

        net_params = model.network_parameters()
        phys_params = model.physics_parameters()
        if grad_clip > 0 and net_params:
            torch.nn.utils.clip_grad_norm_(net_params, grad_clip)
        if grad_clip_phys > 0 and phys_params:
            torch.nn.utils.clip_grad_norm_(phys_params, grad_clip_phys)
        optimizer.step()

        summary = model.conductivity_summary()
        row: Dict[str, object] = {
            "epoch": epoch,
            "loss_total": float(total_loss.detach().item()),
            "k0_hat": summary["K0"],
            "k1_hat": summary["K1"],
            "k0_rel_err": abs(float(summary["K0"]) - k0_target) / abs(k0_target),
            "k1_rel_err": abs(float(summary["K1"]) - k1_target) / abs(k1_target),
        }
        for key in ("data", "pde", "boundary", "initial"):
            if key in losses and isinstance(losses[key], torch.Tensor):
                row[f"loss_{key}"] = float(losses[key].detach().item())
        history.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "inverse_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    final_summary = model.conductivity_summary()
    checkpoint = {
        "schema_version": "pinn-v0.3",
        "mode": "inverse",
        "sensor_file": sensor_file,
        "model_config": dict(model.model_config),
        "model_state_dict": model.model.state_dict(),
        "physics_state_dict": model.physics_params.state_dict(),
        "scaling": scaling,
        "material_reference": mat_ref,
        "k0_init": final_summary["k0_init"],
        "k1_init": final_summary["k1_init"],
        "k0_hat": final_summary["K0"],
        "k1_hat": final_summary["K1"],
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "lr_phys": lr_phys,
    }
    ckpt_path = out_dir / "inverse_model.pt"
    torch.save(checkpoint, ckpt_path)

    metrics: Dict[str, object] = {
        "schema_version": "pinn-v0.3",
        "mode": "inverse",
        "sensor_file": sensor_file,
        "epochs": epochs,
        "batch_size": batch_size,
        "final_loss_total": history[-1]["loss_total"],
        "k0_true": k0_target,
        "k1_true": k1_target,
        "k0_rel_error": abs(float(final_summary["K0"]) - k0_target) / abs(k0_target),
        "k1_rel_error": abs(float(final_summary["K1"]) - k1_target) / abs(k1_target),
        "conductivity": final_summary,
        "history_file": str(history_path),
        "checkpoint_file": str(ckpt_path),
    }
    metrics_path = out_dir / "inverse_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train v0.3 InversePINN for K0/K1 discovery.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--sensor-file", type=str, default=DEFAULT_SENSOR_FILE)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-phys", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-clip-phys", type=float, default=1.0)
    parser.add_argument("--k0-init", type=float, default=None)
    parser.add_argument("--k1-init", type=float, default=None)
    parser.add_argument("--k0-true", type=float, default=None)
    parser.add_argument("--k1-true", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-hidden-layers", type=int, default=4)
    parser.add_argument("--activation", type=str, default="tanh")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/pinn_v03_inverse_run"))
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    metrics = run_inverse_training(
        data_dir=args.data_dir,
        sensor_file=args.sensor_file,
        k0_init=args.k0_init,
        k1_init=args.k1_init,
        k0_true=args.k0_true,
        k1_true=args.k1_true,
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.num_hidden_layers,
        activation=args.activation,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_phys=args.lr_phys,
        grad_clip=args.grad_clip,
        grad_clip_phys=args.grad_clip_phys,
        init_checkpoint=args.init_checkpoint,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
