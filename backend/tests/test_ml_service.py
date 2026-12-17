"""Unit tests for backend ML hyperparameter config loader and PINNService wrapper."""

from pathlib import Path
from pydantic import ValidationError
import pytest

from ml.config_loader import HyperparameterConfig, load_hyperparameters
from ml.pinn_service import PINNService


def test_load_default_hyperparameters():
    cfg = load_hyperparameters()
    assert isinstance(cfg, HyperparameterConfig)
    assert cfg.lr == pytest.approx(0.001)
    assert cfg.epochs == 2000
    assert cfg.loss_weights.pde == pytest.approx(1.0)
    assert cfg.loss_weights.data == pytest.approx(5.0)


def test_load_hyperparameters_with_overrides():
    cfg = load_hyperparameters(
        overrides={
            "lr": 5e-4,
            "epochs": 500,
            "activation": "sin",
            "loss_weights": {"pde": 2.5},
        }
    )
    assert cfg.lr == pytest.approx(5e-4)
    assert cfg.epochs == 500
    assert cfg.activation == "sin"
    assert cfg.loss_weights.pde == pytest.approx(2.5)
    assert cfg.loss_weights.boundary == pytest.approx(1.0)


def test_rejects_invalid_hyperparameters():
    with pytest.raises(ValidationError):
        load_hyperparameters(overrides={"lr": -0.01})

    with pytest.raises(ValidationError):
        load_hyperparameters(overrides={"epochs": 0})

    with pytest.raises(ValidationError):
        load_hyperparameters(overrides={"loss_weights": {"data": -1.0}})


def test_pinn_service_predict_and_status():
    cfg = load_hyperparameters(overrides={"device": "cpu", "hidden_dim": 16, "num_hidden_layers": 2})
    service = PINNService(config=cfg, model_version="pinn-test-v1")

    status = service.get_status()
    assert status["model_version"] == "pinn-test-v1"
    assert status["device"] == "cpu"
    assert status["parameter_count"] > 0
    assert status["checkpoint_loaded"] is False

    result = service.predict(
        coordinates=[[0.0, 0.0, 0.0], [0.2, 0.5, 0.1], [-0.1, 1.0, 0.0]],
        time_steps=[0.0, 5.0],
    )
    assert result["num_coordinates"] == 3
    assert result["time_steps"] == [0.0, 5.0]
    assert len(result["fields"]) == 2
    assert len(result["fields"][0]["temperatures_k"]) == 3
    assert result["inference_time_ms"] >= 0.0


def test_pinn_service_checkpoint_roundtrip(tmp_path: Path):
    cfg = load_hyperparameters(overrides={"device": "cpu", "hidden_dim": 16, "num_hidden_layers": 2})
    service = PINNService(config=cfg)
    coords = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    before = service.predict(coords, [1.0])["fields"][0]["temperatures_k"]

    ckpt_path = service.save_checkpoint(tmp_path / "pinn_ckpt.pt")
    assert ckpt_path.exists()

    reloaded = PINNService(config=cfg, checkpoint_path=ckpt_path)
    assert reloaded.checkpoint_loaded is True
    after = reloaded.predict(coords, [1.0])["fields"][0]["temperatures_k"]
    assert after == pytest.approx(before)
