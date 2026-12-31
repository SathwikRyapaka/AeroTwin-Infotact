"""Repeated, warm-up-aware reliability benchmark for AeroTwin PINN v0.3."""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch

from backend.ml.benchmark_pinn_v03 import (
    DEFAULT_DATA_DIR,
    RESULT_DIR,
    PINN,
    get_workload_size,
    load_v03_config,
    load_v03_training_datasets,
    resolve_device,
    run_residual_benchmark,
    validate_gradients,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repeated reliability benchmark for AeroTwin PINN v0.3."
    )
    parser.add_argument("--mode", choices=("smoke", "actual", "scaled"), required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--points", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--gradient-points", type=int, default=32)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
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
    if args.warmup_runs < 0:
        parser.error("--warmup-runs cannot be negative.")
    if args.repeats <= 0:
        parser.error("--repeats must be positive.")

    return args


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    # Check the destination before loading data or running benchmarks.
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULT_DIR / f"{args.mode}_reliable.json"

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing result: {output_path}"
        )

    if not args.data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"Mode: {args.mode}")
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Warm-up runs: {args.warmup_runs}")
    print(f"Measured trials: {args.repeats}")
    print(f"Random seed: {args.seed}")

    config = load_v03_config(args.data_dir)
    datasets = load_v03_training_datasets(args.data_dir)
    inputs = datasets["collocation"]["inputs"]

    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError(f"Expected collocation shape (N, 4), got {inputs.shape}")
    if not bool(torch.isfinite(inputs).all().item()):
        raise ValueError("Collocation data contains non-finite values.")

    material = config["material"]
    scaling = config["scaling"]
    point_count = get_workload_size(args.mode, inputs.shape[0], args.points)

    print(f"Dataset rows: {inputs.shape[0]}")
    print(f"Points per run: {point_count}")
    print(f"Chunk size: {args.chunk_size}")
    print(f"Architecture: {args.hidden_dim} x {args.hidden_layers}")

    model = PINN(
        in_features=4,
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.hidden_layers,
        out_features=1,
        activation="tanh",
    ).to(device)

    def run_once() -> dict:
        return run_residual_benchmark(
            model=model,
            inputs=inputs,
            mode=args.mode,
            point_count=point_count,
            chunk_size=args.chunk_size,
            device=device,
            material=material,
            scaling=scaling,
        )

    # Warm-ups are executed but excluded from measured statistics.
    for index in range(args.warmup_runs):
        print(f"Warm-up {index + 1}/{args.warmup_runs}")
        result = run_once()
        if not result["all_residuals_finite"]:
            raise FloatingPointError("Non-finite residual detected during warm-up.")

    trials = []
    for index in range(args.repeats):
        print(f"Measured trial {index + 1}/{args.repeats}")
        result = run_once()

        if not result["all_residuals_finite"]:
            raise FloatingPointError(
                f"Non-finite residual detected in trial {index + 1}."
            )

        trials.append(result)

    elapsed = [trial["elapsed_seconds"] for trial in trials]
    throughput = [trial["points_per_second"] for trial in trials]

    median_elapsed = statistics.median(elapsed)
    mean_elapsed = statistics.mean(elapsed)
    elapsed_stddev = statistics.pstdev(elapsed)

    benchmark = {
        "mode": args.mode,
        "requested_points_per_trial": point_count,
        "warmup_runs": args.warmup_runs,
        "measured_repeats": args.repeats,
        "trials": trials,
        "summary": {
            "median_elapsed_seconds": median_elapsed,
            "mean_elapsed_seconds": mean_elapsed,
            "min_elapsed_seconds": min(elapsed),
            "max_elapsed_seconds": max(elapsed),
            "elapsed_population_stddev_seconds": elapsed_stddev,
            "elapsed_coefficient_of_variation": (
                elapsed_stddev / mean_elapsed if mean_elapsed > 0 else None
            ),
            "median_points_per_second": statistics.median(throughput),
            "mean_points_per_second": statistics.mean(throughput),
            "all_trials_residuals_finite": all(
                trial["all_residuals_finite"] for trial in trials
            ),
        },
    }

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
            "Scaled workload repeats actual collocation rows deterministically; "
            "it does not represent the same number of unique physical observations."
            if args.mode == "scaled"
            else "Evaluations use actual dataset rows."
        ),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "precision": "float32",
        "seed": args.seed,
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

    # Exclusive creation also protects against a file appearing after the
    # initial existence check.
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    summary = benchmark["summary"]
    print("\nReliability benchmark completed.")
    print(f"Median elapsed: {summary['median_elapsed_seconds']:.3f} seconds")
    print(
        "Median throughput: "
        f"{summary['median_points_per_second']:.2f} points/second"
    )
    print(
        f"Elapsed range: {summary['min_elapsed_seconds']:.3f} - "
        f"{summary['max_elapsed_seconds']:.3f} seconds"
    )
    print("All residuals finite:", summary["all_trials_residuals_finite"])

    if gradient_result is not None:
        print("Gradient validation:", gradient_result["backward_pass"])
        print("Gradient norm:", gradient_result["gradient_norm"])

    print(f"Saved result: {output_path}")


if __name__ == "__main__":
    main()
