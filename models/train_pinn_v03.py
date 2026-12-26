"""Full PyTorch PINN training loop (Adam + L-BFGS fine-tuning) on Dataset v0.3."""

from pathlib import Path
import sys
from typing import Dict, Optional
import torch
import torch.nn as nn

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
    V03_L_REF_M,
    V03_RHO,
    V03_T_BASE_K,
    V03_T_REF_S,
    V03_T_SCALE_K,
)
from data.package_bundles import package_v03_bundles  # noqa: E402
from ml.training_logger import TrainingRunLogger  # noqa: E402
from models.pinn_model import PINN  # noqa: E402


class NondimThermalPINN(nn.Module):
    """Wraps a normalized-input PINN so forward(xyzt_SI) outputs temperature in Kelvin."""

    def __init__(self, hidden_dim: int = 64, num_hidden_layers: int = 4):
        super().__init__()
        self.net = PINN(
            in_features=4,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            out_features=1,
            activation="tanh",
        )

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        x_star = xyzt[:, 0:3] / V03_L_REF_M
        t_star = xyzt[:, 3:4] / V03_T_REF_S
        norm_in = torch.cat([x_star, t_star], dim=1)
        t_star_out = self.net(norm_in)
        return V03_T_BASE_K + V03_T_SCALE_K * t_star_out


def compute_nondim_losses(
    model: NondimThermalPINN,
    colloc_pts: torch.Tensor,
    surf_pts: torch.Tensor,
    surf_n: torch.Tensor,
    surf_h: torch.Tensor,
    surf_tgas: torch.Tensor,
    ic_pts: torch.Tensor,
    ic_t: torch.Tensor,
    sens_pts: torch.Tensor,
    sens_t: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute nondimensional PDE, Robin BC, IC, and sensor data losses for Dataset v0.3."""
    # 1. PDE residual on interior collocation points (nondimensionalized)
    c_req = colloc_pts.detach().clone().requires_grad_(True)
    T_c = model(c_req)
    g_c = torch.autograd.grad(T_c, c_req, torch.ones_like(T_c), create_graph=True)[0]
    Tx, Ty, Tz, Tt = g_c[:, 0:1], g_c[:, 1:2], g_c[:, 2:3], g_c[:, 3:4]
    Txx = torch.autograd.grad(Tx, c_req, torch.ones_like(Tx), create_graph=True, retain_graph=True)[0][:, 0:1]
    Tyy = torch.autograd.grad(Ty, c_req, torch.ones_like(Ty), create_graph=True, retain_graph=True)[0][:, 1:2]
    Tzz = torch.autograd.grad(Tz, c_req, torch.ones_like(Tz), create_graph=True, retain_graph=True)[0][:, 2:3]

    k_c = V03_K0 + V03_K1 * (T_c - V03_T_BASE_K)
    cp_c = V03_CP0 + V03_CP1 * (T_c - V03_T_BASE_K)
    pde_scale = V03_RHO * V03_CP0 * (V03_T_SCALE_K / V03_T_REF_S)
    r_pde = (V03_RHO * cp_c * Tt - (k_c * (Txx + Tyy + Tzz) + V03_K1 * (Tx**2 + Ty**2 + Tz**2))) / pde_scale
    l_pde = torch.mean(r_pde**2)

    # 2. Robin convection BC residual on surface points (nondimensionalized)
    s_req = surf_pts.detach().clone().requires_grad_(True)
    T_s = model(s_req)
    g_s = torch.autograd.grad(T_s, s_req, torch.ones_like(T_s), create_graph=True)[0]
    dT_dn = g_s[:, 0:1] * surf_n[:, 0:1] + g_s[:, 1:2] * surf_n[:, 1:2] + g_s[:, 2:3] * surf_n[:, 2:3]
    k_s = V03_K0 + V03_K1 * (T_s - V03_T_BASE_K)
    bc_scale = 2000.0 * V03_T_SCALE_K
    r_bc = (k_s * dT_dn + surf_h * (T_s - surf_tgas)) / bc_scale
    l_bc = torch.mean(r_bc**2)

    # 3. Initial condition loss (nondimensional)
    T_ic = model(ic_pts)
    l_ic = torch.mean(((T_ic - ic_t) / V03_T_SCALE_K) ** 2)

    # 4. Sparse sensor data loss (nondimensional)
    T_sens = model(sens_pts)
    l_data = torch.mean(((T_sens - sens_t) / V03_T_SCALE_K) ** 2)

    total = 1.0 * l_pde + 10.0 * l_bc + 10.0 * l_ic + 10.0 * l_data
    return {
        "total": total,
        "pde": l_pde,
        "bc": l_bc,
        "ic": l_ic,
        "data": l_data,
    }


def train_pinn_v03(
    adam_epochs: int = 80,
    lbfgs_steps: int = 10,
    batch_colloc: int = 1024,
    batch_surf: int = 512,
    batch_ic: int = 512,
    run_id: str = "pinn_v03_midreview",
    seed: int = 42,
) -> Dict[str, object]:
    """Run Adam + L-BFGS PINN training on packaged v0.3 bundle and save weights + logs."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle_path = _REPO_ROOT / "datasets" / "bundles" / "v03_training_bundle.pt"
    if not bundle_path.exists():
        package_v03_bundles()

    bundle = torch.load(bundle_path, map_location=device)
    colloc_all = bundle["collocation_inputs"].to(device)
    surf_all = bundle["surface_inputs"].to(device)
    surf_n_all = bundle["surface_normals"].to(device)
    surf_h_all = bundle["surface_h"].to(device)
    surf_tgas_all = bundle["surface_t_gas"].to(device)
    ic_all = bundle["ic_inputs"].to(device)
    ic_t_all = bundle["ic_targets"].to(device)
    sens_all = bundle["sensor_inputs"].to(device)
    sens_t_all = bundle["sensor_targets"].to(device)
    val_in = bundle["val_inputs"].to(device)
    val_t = bundle["val_targets"].to(device)

    model = NondimThermalPINN(hidden_dim=64, num_hidden_layers=4).to(device)
    logger = TrainingRunLogger(run_id=run_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

    for epoch in range(1, adam_epochs + 1):
        model.train()
        c_idx = torch.randint(0, len(colloc_all), (min(batch_colloc, len(colloc_all)),), device=device)
        s_idx = torch.randint(0, len(surf_all), (min(batch_surf, len(surf_all)),), device=device)
        i_idx = torch.randint(0, len(ic_all), (min(batch_ic, len(ic_all)),), device=device)

        optimizer.zero_grad()
        losses = compute_nondim_losses(
            model,
            colloc_all[c_idx],
            surf_all[s_idx],
            surf_n_all[s_idx],
            surf_h_all[s_idx],
            surf_tgas_all[s_idx],
            ic_all[i_idx],
            ic_t_all[i_idx],
            sens_all,
            sens_t_all,
        )
        losses["total"].backward()
        optimizer.step()

        logger.log_epoch(
            epoch=epoch,
            total_loss=float(losses["total"].item()),
            data_loss=float(losses["data"].item()),
            pde_loss=float(losses["pde"].item()),
            bc_loss=float(losses["bc"].item()),
            ic_loss=float(losses["ic"].item()),
            lr=2e-3,
        )

    # L-BFGS fine-tuning on fixed representative collocation/surface/IC/sensor batch
    c_fix = colloc_all[: min(batch_colloc, len(colloc_all))]
    s_fix = surf_all[: min(batch_surf, len(surf_all))]
    sn_fix = surf_n_all[: min(batch_surf, len(surf_n_all))]
    sh_fix = surf_h_all[: min(batch_surf, len(surf_h_all))]
    sg_fix = surf_tgas_all[: min(batch_surf, len(surf_tgas_all))]
    i_fix = ic_all[: min(batch_ic, len(ic_all))]
    it_fix = ic_t_all[: min(batch_ic, len(ic_t_all))]

    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=5, history_size=20)
    for step in range(1, lbfgs_steps + 1):
        latest: Dict[str, float] = {}

        def closure():
            lbfgs.zero_grad()
            losses = compute_nondim_losses(
                model, c_fix, s_fix, sn_fix, sh_fix, sg_fix, i_fix, it_fix, sens_all, sens_t_all
            )
            losses["total"].backward()
            latest["total"] = float(losses["total"].item())
            latest["data"] = float(losses["data"].item())
            latest["pde"] = float(losses["pde"].item())
            latest["bc"] = float(losses["bc"].item())
            latest["ic"] = float(losses["ic"].item())
            return losses["total"]

        lbfgs.step(closure)
        logger.log_epoch(
            epoch=adam_epochs + step,
            total_loss=latest["total"],
            data_loss=latest["data"],
            pde_loss=latest["pde"],
            bc_loss=latest["bc"],
            ic_loss=latest["ic"],
            lr=0.5,
        )

    log_paths = logger.flush()

    # Evaluate relative L2 error on a validation subset (never trained on)
    model.eval()
    with torch.no_grad():
        val_sub_in = val_in[::10]
        val_sub_t = val_t[::10]
        pred = model(val_sub_in)
        rel_l2 = float(torch.linalg.norm(pred - val_sub_t) / torch.linalg.norm(val_sub_t))
        rmse_k = float(torch.sqrt(torch.mean((pred - val_sub_t) ** 2)))

    ckpt_dir = _REPO_ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_id}.pt"
    torch.save(
        {
            "run_id": run_id,
            "model_version": "pinn-v0.3",
            "model_state_dict": model.state_dict(),
            "net_state_dict": model.net.state_dict(),
            "val_rel_l2": rel_l2,
            "val_rmse_k": rmse_k,
        },
        ckpt_path,
    )

    return {
        "checkpoint": ckpt_path,
        "csv_log": log_paths["csv"],
        "json_log": log_paths["json"],
        "val_rel_l2": rel_l2,
        "val_rmse_k": rmse_k,
    }


if __name__ == "__main__":
    summary = train_pinn_v03()
    print("Training complete:", summary)
