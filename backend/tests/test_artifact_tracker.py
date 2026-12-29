"""Unit tests for ArtifactTracker storage convention and manifest tracking."""

from pathlib import Path
import json

from ml.artifact_tracker import ArtifactTracker
from ml.config_loader import load_hyperparameters
from ml.pinn_service import PINNService


def test_default_artifact_directories_exist():
    tracker = ArtifactTracker()
    assert tracker.checkpoints_dir.name == "checkpoints"
    assert tracker.metrics_dir.name == "metrics"
    assert tracker.checkpoints_dir.exists()
    assert tracker.metrics_dir.exists()


def test_save_checkpoint_and_log_metrics(tmp_path: Path):
    tracker = ArtifactTracker(base_dir=tmp_path)
    cfg = load_hyperparameters(overrides={"device": "cpu", "hidden_dim": 16, "num_hidden_layers": 2})
    service = PINNService(config=cfg)

    run_id = tracker.build_run_id("pinn", tag="week2")
    ckpt = tracker.save_checkpoint(
        run_id=run_id,
        model_state_dict=service.model.state_dict(),
        hyperparameters=cfg.model_dump(),
        metadata={"epoch": 100},
    )
    metrics_file = tracker.log_metrics(
        run_id=run_id,
        metrics={"total_loss": 0.012, "pde_residual": 1.4e-4},
        hyperparameters=cfg.model_dump(),
    )

    assert ckpt.exists()
    assert ckpt.parent == tracker.checkpoints_dir
    assert metrics_file.exists()
    assert metrics_file.parent == tracker.metrics_dir

    logged = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert logged["run_id"] == run_id
    assert logged["metrics"]["pde_residual"] == 1.4e-4

    runs = tracker.list_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == run_id
    assert tracker.get_latest_checkpoint(prefix="pinn_week2") == ckpt
