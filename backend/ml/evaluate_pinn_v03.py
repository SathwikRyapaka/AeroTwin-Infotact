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


def load_eval_npz(
    eval_npz: Path,
    coord_key_arg: str | None = None,
    temp_key_arg: str | None = None,
    pde_only: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, str, str | None, list[str]]:
    with np.load(eval_npz) as data:
        files = list(data.files)
        coord_key = coord_key_arg or next(
            (k for k in ("val_inputs", "coords", "X", "x", "inputs", "points") if k in data.files),
            None,
        )
        if coord_key is None:
            raise KeyError(f"Expected coordinate key in {eval_npz}; found {files}")
        coords_np = data[coord_key].astype(np.float32)

        if pde_only:
            return coords_np, None, coord_key, None, files

        temp_key = temp_key_arg or next(
            (
                k
                for k in ("val_targets", "temp_k", "T", "temp", "temperature", "targets", "y")
                if k in data.files
            ),
            None,
        )
        if temp_key is None:
            raise KeyError(f"Expected temperature key in {eval_npz}; found {files}")
        target_k = data[temp_key].astype(np.float64).reshape(-1)
    return coords_np, target_k, coord_key, temp_key, files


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


def main() -> None:
    ap = argparse.ArgumentParser(description="PINN v0.3 Day 23 comprehensive evaluator")
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--eval-npz", required=True, type=Path)
    ap.add_argument("--coord-key", type=str, default=None)
    ap.add_argument("--temp-key", type=str, default=None)
    ap.add_argument("--pde-only", action="store_true")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--rho", type=float, default=8190.0)
    ap.add_argument("--cp0", type=float, default=435.0)
    ap.add_argument("--cp1", type=float, default=0.2)
    ap.add_argument("--k0", type=float, default=11.4)
    ap.add_argument("--k1", type=float, default=0.016)
    ap.add_argument("--t-ref", type=float, default=1000.0)
    ap.add_argument("--t-offset", type=float, default=300.0)
    ap.add_argument("--l-ref", type=float, default=0.01)
    ap.add_argument("--time-ref", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=Path("results/day23_eval/metrics.json"))
    args = ap.parse_args()

    device = select_device(args.device)
    model = load_model(args.checkpoint, device)

    coords_np, target_k, coord_key, temp_key, bundle_keys = load_eval_npz(
        args.eval_npz, args.coord_key, args.temp_key, pde_only=args.pde_only
    )

    err_metrics = None
    if not args.pde_only and target_k is not None:
        preds_k = []
        with torch.no_grad():
            for start in range(0, len(coords_np), args.batch_size):
                batch = torch.from_numpy(coords_np[start : start + args.batch_size]).to(device)
                pred_norm = model(batch).squeeze(-1).cpu().numpy()
                preds_k.append(pred_norm * args.t_ref + args.t_offset)
        pred_k = np.concatenate(preds_k, axis=0).reshape(-1)
        err_metrics = compute_error_metrics(pred_k, target_k)

    coords_t = torch.from_numpy(coords_np).to(device)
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

    report = {
        "schema": "pinn-v0.3-eval-day23",
        "checkpoint": str(args.checkpoint),
        "eval_npz": str(args.eval_npz),
        "coord_key": coord_key,
        "temp_key": temp_key,
        "pde_only": args.pde_only,
        "bundle_keys": bundle_keys,
        "device": str(device),
        "num_points": int(len(coords_np)),
        "material_ref": {
            "rho": args.rho,
            "cp0": args.cp0,
            "cp1": args.cp1,
            "k0": args.k0,
            "k1": args.k1,
        },
        "temperature_metrics_K": err_metrics,
        "pde_residual_metrics": pde_metrics,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()