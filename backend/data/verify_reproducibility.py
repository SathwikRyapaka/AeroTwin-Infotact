"""Verify AeroTwin Python/PyTorch environment reproducibility and key artifacts."""

import importlib
import json
from pathlib import Path
import platform
import sys
from typing import Any, Dict
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]


def verify_reproducibility(seed: int = 42) -> Dict[str, Any]:
    """Verify deterministic PyTorch/NumPy seeding, package versions, and v0.3 artifacts."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t1 = float(torch.rand(4).sum().item())

    torch.manual_seed(seed)
    t2 = float(torch.rand(4).sum().item())
    assert abs(t1 - t2) < 1e-7, "PyTorch deterministic seed check failed."

    required_pkgs = ["fastapi", "uvicorn", "pydantic", "sqlalchemy", "pg8000", "numpy", "torch"]
    versions: Dict[str, str] = {}
    for pkg in required_pkgs:
        mod = importlib.import_module(pkg)
        versions[pkg] = str(getattr(mod, "__version__", "installed"))

    expected_artifacts = [
        _REPO_ROOT / "datasets" / "bundles" / "v03_training_bundle.pt",
        _REPO_ROOT / "datasets" / "bundles" / "v03_training_bundle.npz",
        _REPO_ROOT / "results" / "pinn_v03_lbfgs" / "pinn_v03_model.pt",
        _REPO_ROOT / "results" / "checkpoints" / "pinn_v03_midreview.pt",
    ]
    artifact_status = {p.name: p.exists() for p in expected_artifacts}

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_device": "cuda" if torch.cuda.is_available() else "cpu",
        "deterministic_seed_ok": True,
        "packages": versions,
        "artifacts": artifact_status,
    }


if __name__ == "__main__":
    report = verify_reproducibility()
    print(json.dumps(report, indent=2))
