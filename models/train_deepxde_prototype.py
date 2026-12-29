"""DeepXDE PINN prototype script solving the 3D turbine heat equation with Adam.

Uses DeepXDE (`model.compile("adam", lr=...)`) when installed, and falls back
to an equivalent native PyTorch Adam prototype using `models.pinn_model.PINN`
and `models.derivatives.compute_pde_residual` so it runs cleanly anywhere.
"""

import argparse
from pathlib import Path
import sys
from typing import Dict

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
for p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ml.training_logger import TrainingRunLogger  # noqa: E402
from models.analytical_benchmark import analytical_3d_heat  # noqa: E402
from models.deepxde_pinn import (  # noqa: E402
    DEEPXDE_AVAILABLE,
    build_deepxde_problem,
    load_deepxde_config,
)
from models.derivatives import compute_pde_residual  # noqa: E402
from models.pinn_model import PINN  # noqa: E402


def run_prototype(
    epochs: int = 50,
    lr: float = 1e-3,
    run_id: str = "deepxde_proto",
    output_dir: Path = None,
) -> Dict[str, float]:
    """Run the PINN heat equation prototype with Adam optimizer."""
    cfg = load_deepxde_config()

    if DEEPXDE_AVAILABLE:
        problem = build_deepxde_problem(cfg)
        model = problem["model"]
        model.compile("adam", lr=lr)
        losshistory, _ = model.train(iterations=epochs)
        final_loss = float(losshistory.loss_train[-1][0])
        return {"backend": "deepxde", "epochs": float(epochs), "final_loss": final_loss}

    # Native PyTorch Adam prototype fallback
    torch.manual_seed(42)
    model = PINN(in_features=4, hidden_dim=32, num_hidden_layers=3, activation="tanh")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    logger = TrainingRunLogger(run_id=run_id, output_dir=output_dir)

    n_colloc = 128
    colloc = torch.rand(n_colloc, 4, dtype=torch.float32)
    colloc[:, 0] = cfg.x_bounds[0] + colloc[:, 0] * (cfg.x_bounds[1] - cfg.x_bounds[0])
    colloc[:, 1] = cfg.y_bounds[0] + colloc[:, 1] * (cfg.y_bounds[1] - cfg.y_bounds[0])
    colloc[:, 2] = cfg.z_bounds[0] + colloc[:, 2] * (cfg.z_bounds[1] - cfg.z_bounds[0])
    colloc[:, 3] = cfg.t_bounds[0] + colloc[:, 3] * (cfg.t_bounds[1] - cfg.t_bounds[0])

    ic_pts = colloc[:32].clone()
    ic_pts[:, 3] = 0.0
    ic_target = analytical_3d_heat(ic_pts, alpha=cfg.alpha)

    final_loss = 0.0
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        res = compute_pde_residual(model, colloc, alpha=cfg.alpha, create_graph=True)
        pde_loss = torch.mean(res**2)
        ic_pred = model(ic_pts)
        data_loss = torch.mean((ic_pred - ic_target) ** 2)
        total_loss = data_loss + pde_loss
        total_loss.backward()
        optimizer.step()

        final_loss = float(total_loss.item())
        logger.log_epoch(
            epoch=epoch,
            total_loss=final_loss,
            data_loss=float(data_loss.item()),
            pde_loss=float(pde_loss.item()),
            bc_loss=0.0,
            lr=lr,
        )

    logger.flush()
    return {"backend": "pytorch_adam_fallback", "epochs": float(epochs), "final_loss": final_loss}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepXDE / Adam PINN prototype")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    summary = run_prototype(epochs=args.epochs, lr=args.lr)
    print("Prototype complete:", summary)
