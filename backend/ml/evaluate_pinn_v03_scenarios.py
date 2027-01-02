import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def select_device(pref: str = "auto") -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PINN4x128(nn.Module):
    """4x128 tanh architecture matching PINN v0.3 (`network.*` keys)."""

    def __init__(self, in_dim: int = 4, width: int = 128, depth: int = 4):
        super().__init__()
        layers = [nn.Linear(in_dim, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def _extract_state_dict(ckpt: object) -> dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
        else:
            state = ckpt
    elif hasattr(ckpt, "state_dict"):
        state = ckpt.state_dict()
    else:
        raise TypeError(f"Unsupported checkpoint format: {type(ckpt).__name__}")

    normalized: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        if nk.startswith("net."):
            nk = "network." + nk[len("net.") :]
        normalized[nk] = v
    return normalized


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = _extract_state_dict(ckpt)
    model = PINN4x128().to(device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(
            f"[warn] load_model mismatch for {checkpoint_path.name}: "
            f"missing={missing}, unexpected={unexpected}"
        )
    model.eval()
    return model


def compute_error_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    err = pred - target
    abs_err = np.abs(err)
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(mse))
    max_err = float(np.max(abs_err))
    denom = float(np.linalg.norm(target))
    rel_l2 = float(np.linalg.norm(err) / denom) if denom > 0 else float("nan")
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "max_error": max_err,
        "rel_l2": rel_l2,
        "pred_min": float(np.min(pred)),
        "pred_max": float(np.max(pred)),
        "target_min": float(np.min(target)),
        "target_max": float(np.max(target)),
    }


def compute_heat_pde_residual(
    model: nn.Module,
    coords: torch.Tensor,
    batch_size: int,
    rho: float,
    cp0: float,
    cp1: float,
    k0: float,
    k1: float,
    t_ref: float,
    t_offset: float,
    l_ref: float,
    time_ref: float,
) -> dict:
    residuals = []
    n = coords.shape[0]
    for start in range(0, n, batch_size):
        x = coords[start : start + batch_size].detach().to(torch.float32).requires_grad_(True)
        T_norm = model(x)
        if T_norm.ndim == 2 and T_norm.shape[1] > 1:
            T_norm = T_norm[:, :1]

        T_k = T_norm * t_ref + t_offset
        cp = cp0 + cp1 * T_k
        k = k0 + k1 * T_k

        grad_T = torch.autograd.grad(
            outputs=T_norm,
            inputs=x,
            grad_outputs=torch.ones_like(T_norm),
            create_graph=True,
            retain_graph=True,
        )[0]

        dT_dx = grad_T[:, 0:1] / l_ref
        dT_dy = grad_T[:, 1:2] / l_ref
        dT_dz = grad_T[:, 2:3] / l_ref
        dT_dt = grad_T[:, 3:4] / time_ref

        flux_x = k * dT_dx
        flux_y = k * dT_dy
        flux_z = k * dT_dz

        div_q = (
            torch.autograd.grad(flux_x, x, torch.ones_like(flux_x), retain_graph=True)[0][:, 0:1] / l_ref
            + torch.autograd.grad(flux_y, x, torch.ones_like(flux_y), retain_graph=True)[0][:, 1:2] / l_ref
            + torch.autograd.grad(flux_z, x, torch.ones_like(flux_z), retain_graph=False)[0][:, 2:3] / l_ref
        )

        residual = rho * cp * (t_ref * dT_dt) - div_q
        residuals.append(residual.detach().cpu().numpy())

    r_all = np.concatenate(residuals, axis=0).reshape(-1)
    abs_r = np.abs(r_all)
    return {
        "mean_pde_residual": float(np.mean(abs_r)),
        "signed_mean_pde_residual": float(np.mean(r_all)),
        "rms_pde_residual": float(np.sqrt(np.mean(r_all ** 2))),
        "max_abs_pde_residual": float(np.max(abs_r)),
    }


def eval_checkpoint_on_slice(
    model: nn.Module,
    coords: np.ndarray,
    targets_k: np.ndarray | None,
    device: torch.device,
    args: argparse.Namespace,
    compute_pde: bool = True,
) -> dict:
    if len(coords) == 0:
        return {
            "num_points": 0,
            "temperature_metrics_K": None,
            "pde_residual_metrics": None,
        }

    preds_k = []
    with torch.no_grad():
        for start in range(0, len(coords), args.batch_size):
            batch = torch.from_numpy(coords[start : start + args.batch_size]).to(device)
            pred_norm = model(batch).squeeze(-1).cpu().numpy()
            preds_k.append(pred_norm * args.t_ref + args.t_offset)
    pred_k = np.concatenate(preds_k, axis=0).reshape(-1)

    err_metrics = compute_error_metrics(pred_k, targets_k) if targets_k is not None else None

    pde_metrics = None
    if compute_pde:
        n_pde = min(len(coords), args.max_pde_points)
        idx = (
            np.linspace(0, len(coords) - 1, n_pde, dtype=np.int64)
            if len(coords) > n_pde
            else np.arange(len(coords))
        )
        coords_t = torch.from_numpy(coords[idx]).to(device)
        pde_metrics = compute_heat_pde_residual(
            model=model,
            coords=coords_t,
            batch_size=min(args.batch_size, 4096),
            rho=args.rho,
            cp0=args.cp0,
            cp1=args.cp1,
            k0=args.k0,
            k1=args.k1,
            t_ref=args.t_ref,
            t_offset=args.t_offset,
            l_ref=args.l_ref,
            time_ref=args.time_ref,
        )

    out = {
        "num_points": int(len(coords)),
        "temperature_metrics_K": err_metrics,
        "pde_residual_metrics": pde_metrics,
    }
    if err_metrics is not None:
        out["regime_diagnostics"] = {
            "clip_threshold_K": args.clip_threshold_k,
            "pred_at_or_above_clip_fraction": float(np.mean(pred_k >= args.clip_threshold_k)),
            "undershoot_threshold_K": args.undershoot_threshold_k,
            "pred_below_undershoot_fraction": float(np.mean(pred_k < args.undershoot_threshold_k)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Day 24 multi-scenario PINN v0.3 evaluator")
    ap.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        default=[
            Path("results/pinn_v03_final_day20/forward_pinn_v03_final.pt"),
            Path("results/pinn_v03_final_day20/inverse_pinn_v03_final.pt"),
        ],
    )
    ap.add_argument("--bundle", type=Path, default=Path("datasets/bundles/v03_training_bundle.npz"))
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--max-pde-points", type=int, default=30000)
    ap.add_argument("--high-temp-threshold-k", type=float, default=850.0)
    ap.add_argument("--clip-threshold-k", type=float, default=848.0)
    ap.add_argument("--undershoot-threshold-k", type=float, default=298.0)
    ap.add_argument("--rho", type=float, default=8190.0)
    ap.add_argument("--cp0", type=float, default=435.0)
    ap.add_argument("--cp1", type=float, default=0.2)
    ap.add_argument("--k0", type=float, default=11.4)
    ap.add_argument("--k1", type=float, default=0.016)
    ap.add_argument("--t-ref", type=float, default=1000.0)
    ap.add_argument("--t-offset", type=float, default=300.0)
    ap.add_argument("--l-ref", type=float, default=0.01)
    ap.add_argument("--time-ref", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=Path("results/day24_eval/scenarios_metrics.json"))
    args = ap.parse_args()

    device = select_device(args.device)
    with np.load(args.bundle) as d:
        val_x = d["val_inputs"].astype(np.float32)
        val_y = d["val_targets"].astype(np.float64).reshape(-1)
        colloc_x = d["collocation_inputs"].astype(np.float32)
        ic_x = d["ic_inputs"].astype(np.float32)
        ic_y = d["ic_targets"].astype(np.float64).reshape(-1)
        sensor_x = d["sensor_inputs"].astype(np.float32)
        sensor_y = d["sensor_targets"].astype(np.float64).reshape(-1)

    high_mask = val_y >= args.high_temp_threshold_k
    boundary_x = np.concatenate([ic_x, sensor_x], axis=0)
    boundary_y = np.concatenate([ic_y, sensor_y], axis=0)

    scenarios = {
        "scenario_1_nominal_validation": (val_x, val_y, True),
        "scenario_2_high_thermal_load_ge_850K": (val_x[high_mask], val_y[high_mask], True),
        "scenario_3_ic_sensor_and_collocation_pde": (boundary_x, boundary_y, False),
    }

    report = {
        "schema": "pinn-v0.3-eval-day24-scenarios",
        "bundle": str(args.bundle),
        "device": str(device),
        "scenarios_defined": {
            "scenario_1_nominal_validation": "Full validation split (val_inputs/val_targets) + PDE check",
            "scenario_2_high_thermal_load_ge_850K": f"Peak heating regime (val_targets >= {args.high_temp_threshold_k} K)",
            "scenario_3_ic_sensor_and_collocation_pde": "Initial condition + sensor targets with interior collocation_inputs PDE residual",
        },
        "checkpoints": {},
    }

    for ckpt_path in args.checkpoints:
        model = load_model(ckpt_path, device)
        ckpt_entry = {"scenarios": {}}
        for name, (coords, targets, do_pde) in scenarios.items():
            res = eval_checkpoint_on_slice(model, coords, targets, device, args, compute_pde=do_pde)
            if name == "scenario_3_ic_sensor_and_collocation_pde":
                colloc_t = torch.from_numpy(colloc_x[: args.max_pde_points]).to(device)
                res["collocation_pde_residual_metrics"] = compute_heat_pde_residual(
                    model=model,
                    coords=colloc_t,
                    batch_size=min(args.batch_size, 4096),
                    rho=args.rho,
                    cp0=args.cp0,
                    cp1=args.cp1,
                    k0=args.k0,
                    k1=args.k1,
                    t_ref=args.t_ref,
                    t_offset=args.t_offset,
                    l_ref=args.l_ref,
                    time_ref=args.time_ref,
                )
            ckpt_entry["scenarios"][name] = res
        report["checkpoints"][str(ckpt_path)] = ckpt_entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
