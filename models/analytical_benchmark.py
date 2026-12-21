"""Analytical 1D and 3D transient heat conduction benchmarks for PINN validation."""

import math
from typing import Dict
import torch


def analytical_1d_heat(
    x: torch.Tensor,
    t: torch.Tensor,
    alpha: float,
    length: float = 1.0,
    t_base: float = 300.0,
    amplitude: float = 100.0,
) -> torch.Tensor:
    """Exact 1D transient heat solution: T(x,t) = T0 + A * exp(-alpha*(pi/L)^2*t) * sin(pi*x/L)."""
    k = math.pi / length
    decay = torch.exp(-alpha * (k**2) * t)
    return t_base + amplitude * decay * torch.sin(k * x)


def analytical_3d_heat(
    coords: torch.Tensor,
    alpha: float,
    lx: float = 0.05,
    ly: float = 0.01,
    lz: float = 0.10,
    t_base: float = 300.0,
    amplitude: float = 200.0,
) -> torch.Tensor:
    """Exact 3D transient heat solution for inputs (N, 4) = [x, y, z, t].

    Satisfies dT/dt = alpha * (T_xx + T_yy + T_zz) identically.
    """
    if coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError("coords must have shape (N, 4)")
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    x = coords[:, 0:1]
    y = coords[:, 1:2]
    z = coords[:, 2:3]
    t = coords[:, 3:4]

    kx, ky, kz = math.pi / lx, math.pi / ly, math.pi / lz
    decay = torch.exp(-alpha * (kx**2 + ky**2 + kz**2) * t)
    spatial = torch.sin(kx * x) * torch.sin(ky * y) * torch.sin(kz * z)
    return t_base + amplitude * decay * spatial


@torch.no_grad()
def evaluate_pinn_accuracy(
    model: torch.nn.Module,
    coords: torch.Tensor,
    alpha: float,
    **analytical_kwargs,
) -> Dict[str, float]:
    """Compare PINN predictions against the exact 3D analytical benchmark solution."""
    target = analytical_3d_heat(coords, alpha=alpha, **analytical_kwargs)
    pred = model(coords)
    diff = pred - target
    mse = float(torch.mean(diff**2).item())
    mae = float(torch.mean(torch.abs(diff)).item())
    denom = float(torch.linalg.norm(target).item())
    rel_l2 = float(torch.linalg.norm(diff).item() / max(denom, 1e-12))
    return {"mse": mse, "mae": mae, "relative_l2": rel_l2}
