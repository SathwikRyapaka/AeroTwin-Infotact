"""Chunked performance and gradient benchmark for AeroTwin PINN v0.3.

This script does not train a model or load/overwrite checkpoints.
The scaled workload repeats existing collocation rows deterministically.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.dataset_loader_v03 import (
    load_v03_config,
    load_v03_training_datasets,
)
from backend.ml.train_pinn_v03 import resolve_device
from models.losses_v03 import compute_pde_residual_v03
from models.pinn_model import PINN


DEFAULT_DATA_DIR = Path(r"C:\Users\Aasis\AeroTwin-data\datasetv03")
RESULT_DIR = PROJECT_ROOT / "results" / "day22_benchmark"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the AeroTwin v0.3 PINN PDE residual."
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "actual", "scaled"),
        required=True,
        help="smoke=small test, actual=real dataset, scaled=repeated 1M workload",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--points", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--gradient-points", type=int, default=32)
    parser.add_argument("--skip-gradient-check", action="store_true")
    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive.")
    if args.hidden_dim <= 0 or args.hidden_layers <= 0:
        parser.error("Model dimensions must be positive.")
    if args.gradient_points <= 0:
        parser.error("--gradient-points must be positive.")
    if args.points is not None and args.points <= 0:
        parser.error("--points must be positive.")

    return args


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_workload_size(
    mode: str,
    available_points: int,
    requested_points: int | None,
) -> int:
    if mode == "smoke":
        return min(requested_points or 256, available_points)
    if mode == "actual":
        if requested_points is not None and requested_points > available_points:
            raise ValueError(
                "Actual mode cannot exceed the number of unique dataset rows."
            )
        return requested_points or available_points
    return requested_points or 1_000_000


def make_batch(
    inputs: torch.Tensor,
    start: int,
    end: int,
    mode: str,
) -> torch.Tensor:
    if mode != "scaled":
        return inputs[start:end]

    # Deterministic cycling through the actual dataset.
    indices = torch.arange(start, end, dtype=torch.long) % inputs.shape[0]
    return inputs[indices]


def run_residual_benchmark(
    model: PINN,
    inputs: torch.Tensor,
    mode: str,
    point_count: int,
    chunk_size: int,
    device: torch.device,
    material: dict,
    scaling: dict,
) -> dict:
    model.eval()
    residual_sum = 0.0
    residual_squared_sum = 0.0
    residual_min = float("inf")
    residual_max = float("-inf")
    finite = True
    processed = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    synchronize(device)
    started = time.perf_counter()

    # PDE derivatives require autograd. Do not use torch.no_grad().
    with torch.enable_grad():
        for start in range(0, point_count, chunk_size):
            end = min(start + chunk_size, point_count)

            batch = make_batch(inputs, start, end, mode).to(device)

            residual = compute_pde_residual_v03(
                model=model,
                inputs=batch,
                k0=material["K0"],
                k1=material["K1"],
                cp0=material["CP0"],
                cp1=material["CP1"],
                rho=material["rho"],
                scaling=scaling,
                create_graph=False,
            )

            detached = residual.detach()
            chunk_finite = bool(torch.isfinite(detached).all().item())
            finite = finite and chunk_finite

            if chunk_finite:
                residual_sum += detached.sum().item()
                residual_squared_sum += detached.square().sum().item()
                residual_min = min(residual_min, detached.min().item())
                residual_max = max(residual_max, detached.max().item())

            processed += batch.shape[0]

            del batch, residual, detached

    synchronize(device)
    elapsed = time.perf_counter() - started

    result = {
        "mode": mode,
        "requested_points": point_count,
        "processed_points": processed,
        "chunk_size": chunk_size,
        "chunks": (point_count + chunk_size - 1) // chunk_size,
        "elapsed_seconds": elapsed,
        "points_per_second": processed / elapsed if elapsed > 0 else None,
        "all_residuals_finite": finite,
        "residual_mean": residual_sum / processed if finite else None,
        "residual_rmse": (
            (residual_squared_sum / processed) ** 0.5 if finite else None
        ),
        "residual_min": residual_min if finite else None,
        "residual_max": residual_max if finite else None,
    }

    if device.type == "cuda":
        result["cuda_peak_memory_allocated_mb"] = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        )
        result["cuda_peak_memory_reserved_mb"] = (
            torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        )
    else:
        result["cuda_memory_measurement"] = "Not applicable: CPU execution"

    return result


def validate_gradients(
    model: PINN,
    inputs: torch.Tensor,
    device: torch.device,
    material: dict,
    scaling: dict,
    point_count: int,
) -> dict:
    """Validate that PDE residual gradients reach model parameters."""
    model.train()
    model.zero_grad(set_to_none=True)

    batch = inputs[: min(point_count, inputs.shape[0])].to(device)

    started = time.perf_counter()

    residual = compute_pde_residual_v03(
        model=model,
        inputs=batch,
        k0=material["K0"],
        k1=material["K1"],
        cp0=material["CP0"],
        cp1=material["CP1"],
        rho=material["rho"],
        scaling=scaling,
        create_graph=True,
    )

    loss = residual.square().mean()

    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("Gradient validation loss is non-finite.")

    loss.backward()

    synchronize(device)
    elapsed = time.perf_counter() - started

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    if not gradients:
        raise RuntimeError("No model parameter gradients were produced.")

    all_finite = all(
        bool(torch.isfinite(gradient).all().item())
        for gradient in gradients
    )

    if not all_finite:
        raise FloatingPointError("Non-finite model parameter gradients detected.")

    total_gradient_norm = torch.sqrt(
        sum(gradient.detach().square().sum() for gradient in gradients)
    ).item()

    if total_gradient_norm <= 0:
        raise RuntimeError("Model gradient norm is zero.")

    result = {
        "points": int(batch.shape[0]),
        "loss": float(loss.detach().item()),
        "gradient_tensors": len(gradients),
        "all_gradients_finite": all_finite,
        "gradient_norm": total_gradient_norm,
        "elapsed_seconds": elapsed,
        "backward_pass": "passed",
    }

    model.zero_grad(set_to_none=True)
    return result


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    if not args.data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")

    print(f"Mode: {args.mode}")
    print(f"Selected device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    print("Precision: float32")

    config = load_v03_config(args.data_dir)
    datasets = load_v03_training_datasets(args.data_dir)
    inputs = datasets["collocation"]["inputs"]

    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError(f"Expected collocation shape (N, 4), got {inputs.shape}")

    if not bool(torch.isfinite(inputs).all().item()):
        raise ValueError("Collocation data contains non-finite values.")

    material = config["material"]
    scaling = config["scaling"]

    point_count = get_workload_size(
        args.mode,
        inputs.shape[0],
        args.points,
    )

    print(f"Dataset rows: {inputs.shape[0]}")
    print(f"Requested evaluations: {point_count}")
    print(f"Chunk size: {args.chunk_size}")
    print(f"Architecture: {args.hidden_dim} x {args.hidden_layers}")

    model = PINN(
        in_features=4,
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.hidden_layers,
        out_features=1,
        activation="tanh",
    ).to(device)

    benchmark = run_residual_benchmark(
        model=model,
        inputs=inputs,
        mode=args.mode,
        point_count=point_count,
        chunk_size=args.chunk_size,
        device=device,
        material=material,
        scaling=scaling,
    )

    gradient_result = None
    if not args.skip_gradient_check:
        print("Running separate gradient/backward validation...")
        gradient_result = validate_gradients(
            model=model,
            inputs=inputs,
            device=device,
            material=material,
            scaling=scaling,
            point_count=args.gradient_points,
        )

    output = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": str(config["version"]),
        "dataset_rows": int(inputs.shape[0]),
        "workload_note": (
            "Repeated deterministic cycling of actual dataset rows; "
            "not one million unique physical observations."
            if args.mode == "scaled"
            else "Evaluations use actual dataset rows."
        ),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "precision": "float32",
        "architecture": {
            "in_features": 4,
            "hidden_dim": args.hidden_dim,
            "hidden_layers": args.hidden_layers,
            "out_features": 1,
            "activation": "tanh",
        },
        "material": material,
        "scaling": scaling,
        "benchmark": benchmark,
        "gradient_validation": gradient_result,
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULT_DIR / f"{args.mode}.json"

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark result: {output_path}"
        )

    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print("\nBenchmark completed.")
    print(f"Processed points: {benchmark['processed_points']}")
    print(f"Elapsed seconds: {benchmark['elapsed_seconds']:.3f}")
    print(f"Points/second: {benchmark['points_per_second']:.2f}")
    print(f"Residuals finite: {benchmark['all_residuals_finite']}")

    if gradient_result is not None:
        print(
            "Gradient validation:",
            gradient_result["backward_pass"],
        )
        print("Gradient norm:", gradient_result["gradient_norm"])

    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()
