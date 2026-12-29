import torch
from backend.ml.v03_data import (
    L_REF, T_REF, T_BASE, T_SCALE,
    RHO, CP0_REF, CP1_REF, to_kelvin
)

def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs, inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True, retain_graph=True
    )[0]

def compute_v03_losses(
    model,
    coll_xyzt_star: torch.Tensor,
    surf_xyzt_star: torch.Tensor,
    surf_n: torch.Tensor,
    surf_h: torch.Tensor,
    surf_tgas_k: torch.Tensor,
    ic_xyzt_star: torch.Tensor,
    ic_t_k: torch.Tensor,
    sens_xyzt_star: torch.Tensor,
    sens_t_k: torch.Tensor,
    k0: torch.Tensor,
    k1: torch.Tensor,
    weights=(1.0, 10.0, 10.0, 10.0),
):
    w_pde, w_bc, w_ic, w_data = weights

    x_pde = coll_xyzt_star.detach().requires_grad_(True)
    t_star = model(x_pde)
    t_k = to_kelvin(t_star)
    g = _grad(t_star, x_pde)
    tx, ty, tz, tt = g[:, 0:1], g[:, 1:2], g[:, 2:3], g[:, 3:4]
    txx = _grad(tx, x_pde)[:, 0:1]
    tyy = _grad(ty, x_pde)[:, 1:2]
    tzz = _grad(tz, x_pde)[:, 2:3]

    k_t = k0 + k1 * (t_k - T_BASE)
    cp_t = CP0_REF + CP1_REF * (t_k - T_BASE)
    a_coef = (T_REF * k_t) / (RHO * cp_t * (L_REF ** 2))
    b_coef = (T_REF * k1 * T_SCALE) / (RHO * cp_t * (L_REF ** 2))

    r_pde = tt - (a_coef * (txx + tyy + tzz) + b_coef * (tx**2 + ty**2 + tz**2))
    loss_pde = (r_pde ** 2).mean()

    x_bc = surf_xyzt_star.detach().requires_grad_(True)
    ts_star = model(x_bc)
    ts_k = to_kelvin(ts_star)
    gs = _grad(ts_star, x_bc)
    dtdn = (T_SCALE / L_REF) * (
        gs[:, 0:1] * surf_n[:, 0:1] +
        gs[:, 1:2] * surf_n[:, 1:2] +
        gs[:, 2:3] * surf_n[:, 2:3]
    )
    ks_t = k0 + k1 * (ts_k - T_BASE)
    r_bc = ks_t * dtdn + surf_h * (ts_k - surf_tgas_k)
    loss_bc = ((r_bc / (surf_h * T_SCALE + 1e-8)) ** 2).mean()

    ic_pred = to_kelvin(model(ic_xyzt_star))
    loss_ic = (((ic_pred - ic_t_k) / T_SCALE) ** 2).mean()

    sens_pred = to_kelvin(model(sens_xyzt_star))
    loss_data = (((sens_pred - sens_t_k) / T_SCALE) ** 2).mean()

    total = w_pde * loss_pde + w_bc * loss_bc + w_ic * loss_ic + w_data * loss_data
    return total, {
        "pde": float(loss_pde.detach()),
        "bc": float(loss_bc.detach()),
        "ic": float(loss_ic.detach()),
        "data": float(loss_data.detach()),
    }
