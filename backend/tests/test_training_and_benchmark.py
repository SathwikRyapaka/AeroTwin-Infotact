"""Unit tests for TrainingRunLogger, analytical benchmark, collocation verifier, and prototype."""

from pathlib import Path
import csv
import json
import sys

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.verify_collocation import plot_collocation_coverage, verify_collocation_distribution  # noqa: E402
from ml.training_logger import TrainingRunLogger  # noqa: E402
from models.analytical_benchmark import (  # noqa: E402
    analytical_1d_heat,
    analytical_3d_heat,
    evaluate_pinn_accuracy,
)
from models.pinn_model import PINN  # noqa: E402
from models.train_deepxde_prototype import run_prototype  # noqa: E402


def test_training_run_logger_csv_and_json(tmp_path: Path):
    logger = TrainingRunLogger(run_id="run_test_01", output_dir=tmp_path)
    logger.log_epoch(epoch=1, total_loss=1.5, data_loss=0.8, pde_loss=0.5, bc_loss=0.2)
    logger.log_epoch(epoch=2, total_loss=0.9, data_loss=0.4, pde_loss=0.35, bc_loss=0.15)
    outputs = logger.flush()

    assert outputs["csv"].exists()
    assert outputs["json"].exists()

    with outputs["csv"].open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert float(rows[1]["pde_loss"]) == pytest.approx(0.35)

    data = json.loads(outputs["json"].read_text(encoding="utf-8"))
    assert data["num_epochs"] == 2
    assert data["history"][0]["epoch"] == 1


def test_analytical_1d_and_3d_benchmarks():
    x = torch.tensor([[0.25], [0.5]])
    t = torch.tensor([[0.0], [1.0]])
    u1d = analytical_1d_heat(x, t, alpha=1e-4)
    assert u1d.shape == (2, 1)

    coords = torch.rand(10, 4)
    u3d = analytical_3d_heat(coords, alpha=3.2e-6)
    assert u3d.shape == (10, 1)
    assert torch.all(torch.isfinite(u3d))

    model = PINN(in_features=4, hidden_dim=16, num_hidden_layers=2)
    metrics = evaluate_pinn_accuracy(model, coords, alpha=3.2e-6)
    assert metrics["mse"] >= 0.0
    assert metrics["relative_l2"] >= 0.0


def test_collocation_verifier_and_plot(tmp_path: Path):
    pts = np.random.default_rng(42).uniform(0.0, 1.0, size=(200, 4))
    summary = verify_collocation_distribution(pts)
    assert set(summary.keys()) == {"x", "y", "z", "t"}
    assert summary["x"]["count"] == 200.0

    plot_path = plot_collocation_coverage(pts, output_path=tmp_path / "cov.png")
    assert plot_path.exists()


def test_deepxde_prototype_runs_adam_step(tmp_path: Path):
    summary = run_prototype(epochs=3, lr=1e-3, run_id="pytest_proto", output_dir=tmp_path)
    assert summary["epochs"] == 3.0
    assert summary["final_loss"] >= 0.0
