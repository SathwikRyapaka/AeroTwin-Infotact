"""Smoke tests for isolated AeroTwin v0.3 PINN training entry point."""

import json
import os
from pathlib import Path

import pytest
import torch

from backend.ml.train_pinn_v03 import (
    create_training_batch_v03,
    parse_arguments,
    train_v03,
)


def _resolve_v03_root() -> str:
    env_dir = os.environ.get("AEROTWIN_V03_DATA_DIR")
    if env_dir:
        return env_dir
    repo_relative = Path(__file__).resolve().parents[1] / "datasets" / "datasetv03"
    if repo_relative.exists():
        return str(repo_relative)
    return r"C:\Users\Aasis\AeroTwin-data\datasetv03"


V03_ROOT = _resolve_v03_root()


def test_create_training_batch_preserves_metadata_alignment():
    # Encode row index in every column so misalignment would be caught immediately.
    n = 20
    idx = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    datasets = {
        "collocation": {"inputs": idx.repeat(1, 4), "targets": None},
        "surface": {
            "inputs": idx.repeat(1, 4),
            "targets": None,
            "normals": torch.tensor([[1.0, 0.0, 0.0]]).repeat(n, 1),
            "h": 1000.0 + idx,
            "T_gas": 900.0 + idx,
            "surface_id": torch.arange(n, dtype=torch.int64).unsqueeze(1),
        },
        "initial": {"inputs": idx.repeat(1, 4), "targets": 300.0 + idx},
        "sensors": {
            "inputs": idx.repeat(1, 4),
            "targets": 400.0 + idx,
            "sensor_id": torch.arange(n, dtype=torch.int64).unsqueeze(1),
            "on_surface": (torch.arange(n, dtype=torch.int64) % 2).unsqueeze(1),
        },
    }

    batch = create_training_batch_v03(
        datasets,
        collocation_batch_size=8,
        surface_batch_size=8,
        initial_batch_size=8,
        sensor_batch_size=8,
        device=torch.device("cpu"),
    )

    surf_row_ids = batch["surface"]["inputs"][:, 0:1]
    assert torch.allclose(batch["surface"]["h"], 1000.0 + surf_row_ids)
    assert torch.allclose(batch["surface"]["T_gas"], 900.0 + surf_row_ids)
    assert torch.equal(batch["surface"]["surface_id"], surf_row_ids.to(torch.int64))

    sens_row_ids = batch["sensors"]["inputs"][:, 0:1]
    assert torch.allclose(batch["sensors"]["targets"], 400.0 + sens_row_ids)
    assert torch.equal(batch["sensors"]["sensor_id"], sens_row_ids.to(torch.int64))
    assert torch.equal(batch["sensors"]["on_surface"], (sens_row_ids.to(torch.int64) % 2))


def test_smoke_forward_and_inverse_checkpoint_and_updates(tmp_path):
    fwd_dir = tmp_path / "fwd"
    fwd_args = parse_arguments([
        "--data-dir", V03_ROOT,
        "--output-dir", str(fwd_dir),
        "--mode", "forward",
        "--hidden-dim", "16",
        "--hidden-layers", "2",
        "--epochs", "2",
        "--collocation-batch-size", "32",
        "--surface-batch-size", "32",
        "--initial-batch-size", "32",
        "--sensor-batch-size", "32",
        "--log-every", "1",
    ])
    fwd_res = train_v03(fwd_args)
    fwd_ckpt = torch.load(fwd_res["checkpoint_path"], weights_only=False)
    assert fwd_ckpt["schema_version"] == "pinn-v0.3"
    assert fwd_ckpt["mode"] == "forward"
    assert fwd_ckpt["k0_hat"] == pytest.approx(11.4, rel=1e-6)
    assert fwd_ckpt["k1_hat"] == pytest.approx(0.016, rel=1e-6)
    assert "overall" in fwd_ckpt["metrics"]
    assert "by_time" in fwd_ckpt["metrics"]
    assert fwd_ckpt["metrics"]["surface_only"] is not None
    assert fwd_ckpt["metrics"]["T_true_below_300K_count"] == 495

    inv_dir = tmp_path / "inv"
    inv_args = parse_arguments([
        "--data-dir", V03_ROOT,
        "--output-dir", str(inv_dir),
        "--mode", "inverse",
        "--k0-init", "8.0",
        "--k1-init", "0.03",
        "--hidden-dim", "16",
        "--hidden-layers", "2",
        "--epochs", "3",
        "--lr-phys", "5e-2",
        "--collocation-batch-size", "32",
        "--surface-batch-size", "32",
        "--initial-batch-size", "32",
        "--sensor-batch-size", "32",
        "--log-every", "1",
    ])
    inv_res = train_v03(inv_args)
    inv_ckpt = torch.load(inv_res["checkpoint_path"], weights_only=False)
    assert inv_ckpt["schema_version"] == "pinn-v0.3"
    assert inv_ckpt["mode"] == "inverse"
    assert inv_ckpt["k0_hat"] != pytest.approx(8.0, rel=1e-6)
    assert inv_ckpt["k1_hat"] != pytest.approx(0.03, rel=1e-6)
    assert "physics_state_dict" in inv_ckpt

    metrics_json = json.loads(Path(inv_res["metrics_path"]).read_text(encoding="utf-8"))
    assert metrics_json["schema_version"] == "pinn-v0.3"
    assert metrics_json["k0_hat"] == inv_ckpt["k0_hat"]


def test_refuses_to_overwrite_protected_v01_dirs():
    args = parse_arguments([
        "--data-dir", V03_ROOT,
        "--output-dir", "results/pinn_smoke_test",
        "--epochs", "1",
    ])
    with pytest.raises(ValueError, match="protected v0.1 path"):
        train_v03(args)
