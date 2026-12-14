import numpy as np
import pandas as pd
import pytest
import torch

from backend.data.dataset_loader import (
    load_training_datasets,
    load_validation_dataset,
    _load_csv
)

from backend.data.coordinate_normalizer import (
    CoordinateNormalizer
)


DATA_DIR = "backend/data"


def test_training_dataset_shapes():
    datasets = load_training_datasets(DATA_DIR)

    assert datasets["collocation"]["inputs"].shape == (20000, 4)
    assert datasets["collocation"]["targets"] is None

    assert datasets["boundary"]["inputs"].shape == (6000, 4)
    assert datasets["boundary"]["targets"].shape == (6000, 1)

    assert datasets["initial"]["inputs"].shape == (4000, 4)
    assert datasets["initial"]["targets"].shape == (4000, 1)

    assert datasets["sensors"]["inputs"].shape == (400, 4)
    assert datasets["sensors"]["targets"].shape == (400, 1)


def test_sensor_id_is_not_model_input():
    datasets = load_training_datasets(DATA_DIR)

    assert datasets["sensors"]["inputs"].shape[1] == 4


def test_validation_is_loaded_separately():
    validation = load_validation_dataset(DATA_DIR)

    assert validation["inputs"].shape == (99000, 4)
    assert validation["targets"].shape == (99000, 1)


def test_minmax_normalization():
    inputs = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 4.0, 6.0, 8.0]
    ])

    normalizer = CoordinateNormalizer("minmax").fit(inputs)
    result = normalizer.transform(inputs)

    expected = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0]
    ])

    assert torch.allclose(result, expected)


def test_zscore_normalization():
    inputs = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 4.0, 6.0, 8.0]
    ])

    normalizer = CoordinateNormalizer("zscore").fit(inputs)
    result = normalizer.transform(inputs)

    assert torch.allclose(
        result.mean(dim=0),
        torch.zeros(4),
        atol=1e-6
    )


def test_inverse_transformation():
    inputs = torch.tensor([
        [0.0, 1.0, 2.0, 3.0],
        [2.0, 5.0, 8.0, 11.0]
    ])

    normalizer = CoordinateNormalizer("minmax").fit(inputs)

    normalized = normalizer.transform(inputs)
    recovered = normalizer.inverse_transform(normalized)

    assert torch.allclose(inputs, recovered)


def test_zero_range_handling():
    inputs = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0]
    ])

    for method in ("minmax", "zscore"):
        normalizer = CoordinateNormalizer(method).fit(inputs)
        result = normalizer.transform(inputs)

        assert torch.isfinite(result).all()
        assert torch.all(result == 0)


def test_normalizer_reuses_training_parameters():
    training = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 4.0, 6.0, 8.0]
    ])

    new_data = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    normalizer = CoordinateNormalizer("minmax").fit(training)

    result = normalizer.transform(new_data)

    assert torch.allclose(result, torch.tensor([[0.5, 0.5, 0.5, 0.5]]))


def test_first_derivative_scaling():
    inputs = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 4.0, 6.0, 8.0]
    ])

    normalizer = CoordinateNormalizer("minmax").fit(inputs)

    factor = normalizer.first_derivative_factor(
        coordinate_index=0,
        temperature_scale=1000.0
    )

    assert torch.isclose(factor, torch.tensor(500.0))


def test_second_derivative_scaling():
    inputs = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 4.0, 6.0, 8.0]
    ])

    normalizer = CoordinateNormalizer("minmax").fit(inputs)

    factor = normalizer.second_derivative_factor(
        coordinate_index=0,
        temperature_scale=1000.0
    )

    assert torch.isclose(factor, torch.tensor(250.0))


def test_invalid_normalizer_method():
    with pytest.raises(ValueError):
        CoordinateNormalizer("invalid")


def test_normalizer_requires_fit():
    normalizer = CoordinateNormalizer("minmax")

    with pytest.raises(RuntimeError):
        normalizer.transform(torch.ones(1, 4))


def test_invalid_csv_data(tmp_path):
    path = tmp_path / "invalid.csv"

    pd.DataFrame({
        "x": [0.1, np.nan],
        "y": [0.2, 0.3],
        "z": [0.3, 0.4],
        "t": [1.0, 2.0]
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        _load_csv(path)


def test_missing_csv_column(tmp_path):
    path = tmp_path / "missing.csv"

    pd.DataFrame({
        "x": [0.1],
        "y": [0.2],
        "z": [0.3]
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        _load_csv(path)


def test_missing_csv_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load_csv(tmp_path / "not_found.csv")

def test_non_numeric_csv_data(tmp_path):
    path = tmp_path / "non_numeric.csv"

    pd.DataFrame({
        "x": ["invalid"],
        "y": [0.2],
        "z": [0.3],
        "t": [1.0]
    }).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Non-numeric"):
        _load_csv(path)


def test_infinite_csv_data(tmp_path):
    path = tmp_path / "infinite.csv"

    pd.DataFrame({
        "x": [np.inf],
        "y": [0.2],
        "z": [0.3],
        "t": [1.0]
    }).to_csv(path, index=False)

    with pytest.raises(ValueError, match="infinite"):
        _load_csv(path)
