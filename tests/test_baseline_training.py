import json
from pathlib import Path

import torch

import backend.ml.train_baseline as baseline
from models.pinn_model import PINN


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_normalization_matches_config():
    config_path = PROJECT_ROOT / "backend" / "data" / "config.json"

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    normalization = config["normalisation"]

    assert normalization["x_scale"] == 0.05
    assert normalization["y_scale"] == 0.01
    assert normalization["z_scale"] == 0.10
    assert normalization["t_scale"] == 10.0
    assert normalization["T_offset"] == 300.0
    assert normalization["T_scale"] == 1000.0


def test_input_normalization():
    inputs = torch.tensor(
        [[0.05, 0.01, 0.10, 10.0]],
        dtype=torch.float32,
    )

    normalization = {
        "x_scale": 0.05,
        "y_scale": 0.01,
        "z_scale": 0.10,
        "t_scale": 10.0,
    }

    normalized = baseline.normalize_inputs(inputs, normalization)

    expected = torch.tensor(
        [[1.0, 1.0, 1.0, 1.0]],
        dtype=torch.float32,
    )

    assert torch.allclose(normalized, expected)


def test_temperature_normalization_and_inverse():
    temperature = torch.tensor(
        [[300.0], [800.0], [1300.0]],
        dtype=torch.float32,
    )

    normalization = {
        "T_offset": 300.0,
        "T_scale": 1000.0,
    }

    normalized = baseline.normalize_temperature(
        temperature,
        normalization,
    )

    expected = torch.tensor(
        [[0.0], [0.5], [1.0]],
        dtype=torch.float32,
    )

    assert torch.allclose(normalized, expected)

    recovered = baseline.denormalize_temperature(
        normalized,
        normalization,
    )

    assert torch.allclose(recovered, temperature)


def test_relative_l2_formula():
    predictions = torch.tensor([[2.0], [4.0]])
    targets = torch.tensor([[1.0], [3.0]])

    metrics = baseline.calculate_metrics(predictions, targets)

    expected = (
        torch.linalg.vector_norm(predictions - targets)
        / torch.linalg.vector_norm(targets)
    ).item()

    assert abs(metrics["Relative_L2"] - expected) < 1e-7


def test_baseline_training_checkpoint_and_reproducibility(
    tmp_path,
    monkeypatch,
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    config = {
        "seed": 42,
        "normalisation": {
            "x_scale": 0.05,
            "y_scale": 0.01,
            "z_scale": 0.10,
            "t_scale": 10.0,
            "T_offset": 300.0,
            "T_scale": 1000.0,
        },
    }

    with (data_dir / "config.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file)

    sensor_inputs = torch.tensor(
        [
            [0.01, 0.002, 0.02, 1.0],
            [0.02, 0.004, 0.04, 2.0],
            [0.03, 0.006, 0.06, 3.0],
            [0.04, 0.008, 0.08, 4.0],
        ],
        dtype=torch.float32,
    )

    sensor_targets = torch.tensor(
        [[400.0], [500.0], [600.0], [700.0]],
        dtype=torch.float32,
    )

    validation_inputs = torch.tensor(
        [
            [0.01, 0.002, 0.02, 1.0],
            [0.02, 0.004, 0.04, 2.0],
            [0.03, 0.006, 0.06, 3.0],
        ],
        dtype=torch.float32,
    )

    validation_targets = torch.tensor(
        [[410.0], [510.0], [610.0]],
        dtype=torch.float32,
    )

    monkeypatch.setattr(
        baseline,
        "load_training_datasets",
        lambda data_dir: {
            "sensors": {
                "inputs": sensor_inputs,
                "targets": sensor_targets,
            }
        },
    )

    monkeypatch.setattr(
        baseline,
        "load_validation_dataset",
        lambda data_dir: {
            "inputs": validation_inputs,
            "targets": validation_targets,
        },
    )

    first = baseline.train_baseline(
        data_dir=data_dir,
        output_path=tmp_path / "first.pt",
        epochs=3,
        learning_rate=1e-3,
        print_every=3,
    )

    second = baseline.train_baseline(
        data_dir=data_dir,
        output_path=tmp_path / "second.pt",
        epochs=3,
        learning_rate=1e-3,
        print_every=3,
    )

    for key, value in first["model"].state_dict().items():
        assert torch.allclose(
            value,
            second["model"].state_dict()[key],
        )

    checkpoint = torch.load(
        first["checkpoint_path"],
        map_location="cpu",
    )

    loaded_model = PINN(**checkpoint["model_config"])
    loaded_model.load_state_dict(checkpoint["model_state_dict"])
    loaded_model.eval()

    normalized_inputs = baseline.normalize_inputs(
        validation_inputs,
        config["normalisation"],
    )

    with torch.no_grad():
        predictions = loaded_model(normalized_inputs)

    assert predictions.shape == (3, 1)
    assert torch.isfinite(predictions).all()
    assert checkpoint["training_rows"] == 4
    assert checkpoint["validation_rows"] == 3
