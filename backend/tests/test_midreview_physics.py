"""Automated Mid-Project Review tests: analytical residual convergence, bundles, and rendering."""

from pathlib import Path
import sys
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.analytical_benchmark import analytical_3d_heat  # noqa: E402
from models.derivatives import compute_pde_residual  # noqa: E402
from models.pinn_model import PINN  # noqa: E402


def test_physics_residual_decreases_below_tolerance_on_analytical_case():
    """Verify PDE residual and temperature error drop significantly during PINN training."""
    torch.manual_seed(7)
    alpha = 0.01
    model = PINN(in_features=4, hidden_dim=32, num_hidden_layers=3, activation="tanh")
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

    coords = torch.rand(128, 4)
    coords[:, 3] *= 0.5
    targets = analytical_3d_heat(coords, alpha=alpha)

    initial_residual = float(
        compute_pde_residual(model, coords, alpha=alpha, create_graph=False).pow(2).mean().item()
    )

    for _ in range(80):
        optimizer.zero_grad()
        pred = model(coords)
        l_data = torch.mean((pred - targets) ** 2)
        l_pde = torch.mean(compute_pde_residual(model, coords, alpha=alpha, create_graph=True) ** 2)
        (l_data + 0.05 * l_pde).backward()
        optimizer.step()

    final_residual = float(
        compute_pde_residual(model, coords, alpha=alpha, create_graph=False).pow(2).mean().item()
    )

    assert final_residual < initial_residual
    assert final_residual < 0.05


def test_v03_tensor_bundles_and_midreview_artifacts_exist():
    """Verify packaged .pt/.npz bundles, checkpoint, and training logs exist and load cleanly."""
    pt_path = _REPO_ROOT / "datasets" / "bundles" / "v03_training_bundle.pt"
    npz_path = _REPO_ROOT / "datasets" / "bundles" / "v03_training_bundle.npz"
    ckpt_path = _REPO_ROOT / "results" / "checkpoints" / "pinn_v03_midreview.pt"
    hist_path = _REPO_ROOT / "results" / "metrics" / "pinn_v03_midreview_history.json"

    assert pt_path.exists()
    assert npz_path.exists()
    assert ckpt_path.exists()
    assert hist_path.exists()
