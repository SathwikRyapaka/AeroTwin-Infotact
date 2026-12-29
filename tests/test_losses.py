import copy

import pytest
import torch
import torch.nn as nn

from models.losses import (
    normalize_inputs,
    normalize_temperature,
    compute_data_loss,
    compute_pde_loss,
    compute_boundary_loss,
    compute_initial_loss,
    compute_composite_loss,
)


NORMALIZATION = {
    "x_scale": 0.05,
    "y_scale": 0.01,
    "z_scale": 0.1,
    "t_scale": 10.0,
    "T_offset": 300.0,
    "T_scale": 1000.0,
}

ALPHAS = (0.01279946, 0.31998653, 0.00319987)


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 1)

    def forward(self, inputs):
        return self.linear(inputs)


class QuadraticTemperatureModel(nn.Module):
    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]

        return t + x**2 + 2 * y**2 + 3 * z**2


def create_datasets():
    return {
        "sensors": {
            "inputs": torch.rand(5, 4),
            "targets": torch.full((5, 1), 500.0),
        },
        "collocation": {
            "inputs": torch.rand(5, 4),
            "targets": None,
        },
        "boundary": {
            "inputs": torch.rand(5, 4),
            "targets": torch.full((5, 1), 300.0),
        },
        "initial": {
            "inputs": torch.rand(5, 4),
            "targets": torch.full((5, 1), 700.0),
        },
    }


def test_normalize_inputs():
    inputs = torch.tensor([[0.05, 0.01, 0.1, 10.0]])
    normalized = normalize_inputs(inputs, NORMALIZATION)

    assert torch.allclose(normalized, torch.ones_like(normalized))


def test_normalize_inputs_preserves_dtype_and_device():
    inputs = torch.rand(5, 4, dtype=torch.float64)

    normalized = normalize_inputs(inputs, NORMALIZATION)

    assert normalized.dtype == inputs.dtype
    assert normalized.device == inputs.device


def test_normalize_temperature():
    targets = torch.tensor([[300.0], [1300.0]])
    normalized = normalize_temperature(targets, NORMALIZATION)

    expected = torch.tensor([[0.0], [1.0]])

    assert torch.allclose(normalized, expected)


@pytest.mark.parametrize(
    "key,value",
    [
        ("x_scale", 0.0),
        ("y_scale", -1.0),
        ("z_scale", float("inf")),
        ("t_scale", float("nan")),
        ("T_scale", 0.0),
        ("T_scale", -100.0),
        ("T_offset", float("inf")),
    ],
)
def test_invalid_normalization_values(key, value):
    normalization = NORMALIZATION.copy()
    normalization[key] = value

    with pytest.raises(ValueError):
        normalize_inputs(torch.rand(5, 4), normalization)


def test_missing_normalization_key():
    normalization = NORMALIZATION.copy()
    del normalization["x_scale"]

    with pytest.raises(ValueError, match="Missing normalization"):
        normalize_inputs(torch.rand(5, 4), normalization)


def test_normalization_rejects_boolean_values():
    normalization = NORMALIZATION.copy()
    normalization["x_scale"] = True

    with pytest.raises(TypeError):
        normalize_inputs(torch.rand(5, 4), normalization)


def test_data_loss_is_finite():
    model = SimpleModel()

    loss = compute_data_loss(
        model,
        torch.rand(5, 4),
        torch.full((5, 1), 500.0),
        NORMALIZATION,
    )

    assert torch.isfinite(loss)


def test_pde_loss_is_finite():
    model = SimpleModel()

    loss = compute_pde_loss(
        model,
        torch.rand(5, 4),
        *ALPHAS,
        NORMALIZATION,
    )

    assert torch.isfinite(loss)


@pytest.mark.parametrize(
    "alpha",
    [
        0.0,
        -1.0,
        float("inf"),
        float("nan"),
    ],
)
def test_pde_loss_rejects_invalid_coefficients(alpha):
    model = SimpleModel()

    with pytest.raises(ValueError):
        compute_pde_loss(
            model,
            torch.rand(5, 4),
            alpha,
            ALPHAS[1],
            ALPHAS[2],
            NORMALIZATION,
        )


def test_pde_loss_rejects_boolean_coefficient():
    model = SimpleModel()

    with pytest.raises(TypeError):
        compute_pde_loss(
            model,
            torch.rand(5, 4),
            True,
            ALPHAS[1],
            ALPHAS[2],
            NORMALIZATION,
        )


def test_boundary_loss_is_finite():
    model = SimpleModel()

    loss = compute_boundary_loss(
        model,
        torch.rand(5, 4),
        torch.full((5, 1), 300.0),
        NORMALIZATION,
    )

    assert torch.isfinite(loss)


def test_initial_loss_is_finite():
    model = SimpleModel()

    loss = compute_initial_loss(
        model,
        torch.rand(5, 4),
        torch.full((5, 1), 700.0),
        NORMALIZATION,
    )

    assert torch.isfinite(loss)


def test_each_individual_loss_supports_gradient_flow():
    datasets = create_datasets()

    loss_functions = {
        "data": lambda model: compute_data_loss(
            model,
            datasets["sensors"]["inputs"],
            datasets["sensors"]["targets"],
            NORMALIZATION,
        ),
        "pde": lambda model: compute_pde_loss(
            model,
            datasets["collocation"]["inputs"],
            *ALPHAS,
            NORMALIZATION,
        ),
        "boundary": lambda model: compute_boundary_loss(
            model,
            datasets["boundary"]["inputs"],
            datasets["boundary"]["targets"],
            NORMALIZATION,
        ),
        "initial": lambda model: compute_initial_loss(
            model,
            datasets["initial"]["inputs"],
            datasets["initial"]["targets"],
            NORMALIZATION,
        ),
    }

    for name, loss_function in loss_functions.items():
        model = SimpleModel()
        loss = loss_function(model)

        loss.backward()

        gradient = model.linear.weight.grad

        assert gradient is not None, name
        assert torch.isfinite(gradient).all(), name
        assert gradient.abs().sum() > 0, name


def test_composite_loss_contains_all_components():
    model = SimpleModel()
    datasets = create_datasets()

    losses = compute_composite_loss(
        model,
        datasets,
        *ALPHAS,
        NORMALIZATION,
    )

    assert set(losses.keys()) == {
        "total",
        "data",
        "pde",
        "boundary",
        "initial",
    }

    assert all(torch.isfinite(value) for value in losses.values())


def test_composite_loss_matches_weighted_sum():
    model = SimpleModel()
    datasets = create_datasets()

    weights = {
        "data": 10.0,
        "pde": 1.0,
        "boundary": 10.0,
        "initial": 10.0,
    }

    losses = compute_composite_loss(
        model,
        datasets,
        *ALPHAS,
        NORMALIZATION,
        weights,
    )

    expected = (
        weights["data"] * losses["data"]
        + weights["pde"] * losses["pde"]
        + weights["boundary"] * losses["boundary"]
        + weights["initial"] * losses["initial"]
    )

    assert torch.allclose(losses["total"], expected)


def test_composite_loss_supports_gradient_flow():
    model = SimpleModel()
    datasets = create_datasets()

    losses = compute_composite_loss(
        model,
        datasets,
        *ALPHAS,
        NORMALIZATION,
    )

    losses["total"].backward()

    assert model.linear.weight.grad is not None
    assert torch.isfinite(model.linear.weight.grad).all()


def test_composite_loss_accepts_zero_weights():
    model = SimpleModel()

    weights = {
        "data": 0.0,
        "pde": 1.0,
        "boundary": 0.0,
        "initial": 0.0,
    }

    losses = compute_composite_loss(
        model,
        create_datasets(),
        *ALPHAS,
        NORMALIZATION,
        weights,
    )

    assert torch.allclose(
        losses["total"],
        losses["pde"],
    )


@pytest.mark.parametrize(
    "invalid_weight",
    [
        -1.0,
        float("inf"),
        float("nan"),
        True,
    ],
)
def test_composite_loss_rejects_invalid_weights(invalid_weight):
    weights = {
        "data": 10.0,
        "pde": 1.0,
        "boundary": 10.0,
        "initial": 10.0,
    }

    weights["data"] = invalid_weight

    with pytest.raises((ValueError, TypeError)):
        compute_composite_loss(
            SimpleModel(),
            create_datasets(),
            *ALPHAS,
            NORMALIZATION,
            weights,
        )


def test_composite_loss_rejects_missing_weight():
    weights = {
        "data": 10.0,
        "pde": 1.0,
        "boundary": 10.0,
    }

    with pytest.raises(ValueError, match="Missing loss weights"):
        compute_composite_loss(
            SimpleModel(),
            create_datasets(),
            *ALPHAS,
            NORMALIZATION,
            weights,
        )


def test_composite_loss_rejects_unexpected_weight():
    weights = {
        "data": 10.0,
        "pde": 1.0,
        "boundary": 10.0,
        "initial": 10.0,
        "extra": 1.0,
    }

    with pytest.raises(ValueError, match="Unexpected loss weights"):
        compute_composite_loss(
            SimpleModel(),
            create_datasets(),
            *ALPHAS,
            NORMALIZATION,
            weights,
        )


@pytest.mark.parametrize(
    "missing_group",
    ["sensors", "collocation", "boundary", "initial"],
)
def test_composite_loss_rejects_missing_dataset_group(missing_group):
    datasets = create_datasets()
    del datasets[missing_group]

    with pytest.raises(ValueError, match="Missing dataset group"):
        compute_composite_loss(
            SimpleModel(),
            datasets,
            *ALPHAS,
            NORMALIZATION,
        )


@pytest.mark.parametrize(
    "group",
    ["sensors", "boundary", "initial"],
)
def test_composite_loss_rejects_missing_targets(group):
    datasets = create_datasets()
    del datasets[group]["targets"]

    with pytest.raises(ValueError, match="Missing targets"):
        compute_composite_loss(
            SimpleModel(),
            datasets,
            *ALPHAS,
            NORMALIZATION,
        )


def test_composite_loss_rejects_missing_inputs():
    datasets = create_datasets()
    del datasets["collocation"]["inputs"]

    with pytest.raises(ValueError, match="Missing inputs"):
        compute_composite_loss(
            SimpleModel(),
            datasets,
            *ALPHAS,
            NORMALIZATION,
        )


def test_composite_loss_rejects_malformed_input_shape():
    datasets = create_datasets()
    datasets["sensors"]["inputs"] = torch.rand(5, 3)

    with pytest.raises(ValueError, match="inputs must have shape"):
        compute_composite_loss(
            SimpleModel(),
            datasets,
            *ALPHAS,
            NORMALIZATION,
        )


def test_composite_loss_rejects_malformed_target_shape():
    datasets = create_datasets()
    datasets["sensors"]["targets"] = torch.rand(5)

    with pytest.raises(ValueError, match="targets must have shape"):
        compute_composite_loss(
            SimpleModel(),
            datasets,
            *ALPHAS,
            NORMALIZATION,
        )


def test_composite_loss_rejects_empty_inputs():
    datasets = create_datasets()
    datasets["sensors"]["inputs"] = torch.empty(0, 4)
    datasets["sensors"]["targets"] = torch.empty(0, 1)

    with pytest.raises(ValueError, match="cannot be empty"):
        compute_composite_loss(
            SimpleModel(),
            datasets,
            *ALPHAS,
            NORMALIZATION,
        )


def test_composite_loss_rejects_non_finite_inputs():
    datasets = create_datasets()
    datasets["sensors"]["inputs"][0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        compute_composite_loss(
            SimpleModel(),
            datasets,
            *ALPHAS,
            NORMALIZATION,
        )


def test_composite_loss_rejects_non_finite_targets():
    datasets = create_datasets()
    datasets["sensors"]["targets"][0, 0] = float("inf")

    with pytest.raises(ValueError, match="finite"):
        compute_composite_loss(
            SimpleModel(),
            datasets,
            *ALPHAS,
            NORMALIZATION,
        )


def test_composite_loss_rejects_invalid_dataset_type():
    with pytest.raises(TypeError, match="datasets must be a dictionary"):
        compute_composite_loss(
            SimpleModel(),
            [],
            *ALPHAS,
            NORMALIZATION,
        )


def test_pde_loss_uses_anisotropic_coefficients():
    model = QuadraticTemperatureModel()
    inputs = torch.zeros((5, 4), dtype=torch.float32)

    alpha_x, alpha_y, alpha_z = ALPHAS

    actual_loss = compute_pde_loss(
        model,
        inputs,
        alpha_x,
        alpha_y,
        alpha_z,
        NORMALIZATION,
    )

    expected_residual = (
        1.0
        - 2 * alpha_x
        - 4 * alpha_y
        - 6 * alpha_z
    )

    expected_loss = expected_residual**2

    assert torch.isclose(
        actual_loss,
        torch.tensor(expected_loss, dtype=torch.float32),
        atol=1e-6,
    )
