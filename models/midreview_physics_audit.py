"""Mid-Project Physics Audit: sensor-free PDE residual, energy balance, and parity plots."""

import json
from pathlib import Path
import sys
from typing import Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.domain_config import (  # noqa: E402
    V03_CP0,
    V03_CP1,
    V03_K0,
    V03_K1,
    V03_RHO,
    V03_T_BASE_K,
    V03_T_REF_S,
    V03_T_SCALE_K,
)
from models.analytical_benchmark import analytical_3d_heat  # noqa: E402
from models.derivatives import compute_pde_residual, compute_v03_pde_residual  # noqa: E402
from models.pinn_model import PINN  # noqa: E402
from models.train_pinn_v03 import NondimThermalPINN  # noqa: E402


def run_analytical_parity_and_audit(results_dir: Path, seed: int = 42) -> Dict[str, float]:
    """Train a quick PINN on 3D analytical heat conduction and generate parity plot."""
    torch.manual_seed(seed)
    alpha = 0.01
    model = PINN(in_features=4, hidden_dim=32, num_hidden_layers=3, activation="tanh")
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    pts = torch.rand(256, 4)
    pts[:, 3] *= 0.5
    targets = analytical_3d_heat(pts, alpha=alpha)

    initial_res = float(compute_pde_residual(model, pts, alpha=alpha, create_graph=False).pow(2).mean().item())
    for _ in range(120):
        opt.zero_grad()
        pred = model(pts)
        l_data = torch.mean((pred - targets) ** 2)
        l_pde = torch.mean(compute_pde_residual(model, pts, alpha=alpha, create_graph=True) ** 2)
        loss = l_data + 0.05 * l_pde
        loss.backward()
        opt.step()

    model.eval()
    eval_pts = torch.rand(400, 4)
    eval_pts[:, 3] *= 0.5
    with torch.no_grad():
        pred_eval = model(eval_pts).squeeze(-1).numpy()
        true_eval = analytical_3d_heat(eval_pts, alpha=alpha).squeeze(-1).numpy()

    final_res = float(compute_pde_residual(model, eval_pts, alpha=alpha, create_graph=False).pow(2).mean().item())
    rmse = float(np.sqrt(np.mean((pred_eval - true_eval) ** 2)))

    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=150)
    ax.scatter(true_eval, pred_eval, s=14, alpha=0.65, color="#13C4C2", edgecolors="#073B3A", linewidths=0.3)
    lo, hi = float(min(true_eval.min(), pred_eval.min())), float(max(true_eval.max(), pred_eval.max()))
    ax.plot([lo, hi], [lo, hi], "--", color="#D4A017", linewidth=2.0, label="Ideal Parity (y = x)")
    ax.set_title("Predicted vs Analytical 3D Heat Conduction Parity")
    ax.set_xlabel("Analytical Ground Truth T*")
    ax.set_ylabel("PINN Predicted T*")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "parity_analytical.png")
    plt.close(fig)

    return {
        "analytical_initial_pde_mse": initial_res,
        "analytical_final_pde_mse": final_res,
        "analytical_rmse": rmse,
    }


def run_v03_physics_audit() -> Dict[str, object]:
    """Audit trained v0.3 PINN in sensor-free regions and generate parity & residual plots."""
    results_dir = _REPO_ROOT / "results"
    metrics_dir = results_dir / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = _REPO_ROOT / "datasets" / "bundles" / "v03_training_bundle.pt"
    ckpt_path = results_dir / "checkpoints" / "pinn_v03_midreview.pt"
    if not bundle_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError("Run package_bundles.py and train_pinn_v03.py before physics audit.")

    bundle = torch.load(bundle_path, map_location="cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    model = NondimThermalPINN(hidden_dim=64, num_hidden_layers=4)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Select sensor-free interior points (distance > 3 mm from all 30 sensors)
    colloc = bundle["collocation_inputs"][:1500]
    sensors_xyz = bundle["sensor_inputs"][:, :3]
    dists = torch.cdist(colloc[:, :3], sensors_xyz)
    min_dist = dists.min(dim=1).values
    sensor_free = colloc[min_dist > 0.003][:500]

    raw_res = compute_v03_pde_residual(model, sensor_free, create_graph=False)
    pde_scale = V03_RHO * V03_CP0 * (V03_T_SCALE_K / V03_T_REF_S)
    nondim_res = (raw_res / pde_scale).squeeze(-1).detach().numpy()

    # Energy balance check: compare stored thermal energy rate vs surface heat flux integral
    surf_pts = bundle["surface_inputs"][:500].detach().clone().requires_grad_(True)
    T_s = model(surf_pts)
    g_s = torch.autograd.grad(T_s, surf_pts, torch.ones_like(T_s))[0]
    dT_dn = (
        g_s[:, 0:1] * bundle["surface_normals"][:500, 0:1]
        + g_s[:, 1:2] * bundle["surface_normals"][:500, 1:2]
        + g_s[:, 2:3] * bundle["surface_normals"][:500, 2:3]
    )
    k_s = V03_K0 + V03_K1 * (T_s - V03_T_BASE_K)
    q_cond = (k_s * dT_dn).detach().numpy()
    q_conv = (bundle["surface_h"][:500] * (bundle["surface_t_gas"][:500] - T_s)).detach().numpy()
    bc_flux_gap = float(np.mean(np.abs(q_cond - q_conv) / (np.abs(q_conv) + 1e-3)))

    # Validation parity plot (Dataset v0.3 FEM ground truth)
    val_in = bundle["val_inputs"][::50]
    val_true = bundle["val_targets"][::50].squeeze(-1).numpy()
    with torch.no_grad():
        val_pred = model(val_in).squeeze(-1).numpy()

    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=150)
    ax.scatter(val_true, val_pred, s=10, alpha=0.55, color="#13C4C2", edgecolors="none")
    lo, hi = float(min(val_true.min(), val_pred.min())), float(max(val_true.max(), val_pred.max()))
    ax.plot([lo, hi], [lo, hi], "--", color="#D4A017", linewidth=2.0, label="Ideal Parity (T_pred = T_FEM)")
    ax.set_title("Mid-Project Parity: PINN v0.3 vs FEM Validation (K)")
    ax.set_xlabel("FEM Ground Truth Temperature (K)")
    ax.set_ylabel("PINN Predicted Temperature (K)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "parity_v03_validation.png")
    plt.close(fig)

    # Sensor-free PDE residual histogram
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=150)
    ax.hist(nondim_res, bins=36, color="#073B3A", edgecolor="#13C4C2", alpha=0.88)
    ax.axvline(0.0, color="#D4A017", linestyle="--", linewidth=1.8, label="Zero Residual Target")
    ax.set_title("Sensor-Free Interior PDE Residual Distribution (Nondimensional)")
    ax.set_xlabel("Nondimensional Heat Equation Residual r_pde*")
    ax.set_ylabel("Collocation Point Count")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "physics_audit_sensor_free.png")
    plt.close(fig)

    analytical_metrics = run_analytical_parity_and_audit(results_dir)

    audit_summary = {
        "model_version": "pinn-v0.3",
        "sensor_free_points_audited": int(sensor_free.shape[0]),
        "sensor_free_mean_abs_nondim_residual": float(np.mean(np.abs(nondim_res))),
        "sensor_free_rms_nondim_residual": float(np.sqrt(np.mean(nondim_res**2))),
        "robin_surface_flux_relative_gap": bc_flux_gap,
        "v03_val_rmse_k": float(np.sqrt(np.mean((val_pred - val_true) ** 2))),
        "v03_val_rel_l2": float(np.linalg.norm(val_pred - val_true) / np.linalg.norm(val_true)),
        **analytical_metrics,
    }
    (metrics_dir / "midreview_physics_audit.json").write_text(
        json.dumps(audit_summary, indent=2), encoding="utf-8"
    )
    return audit_summary


if __name__ == "__main__":
    print(json.dumps(run_v03_physics_audit(), indent=2))
