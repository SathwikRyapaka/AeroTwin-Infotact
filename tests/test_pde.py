import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from models.derivatives import (
    compute_first_derivatives,
    compute_second_derivatives,
    compute_pde_residual,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "backend" / "data" / "config.json"

with CONFIG_PATH.open(encoding="utf-8") as file:
    CONFIG = json.load(file)

ALPHA = CONFIG["physical"]["alpha"]


class PolynomialModel(nn.Module):
    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]

        return x**3 + 2*y**2 + 5*z**4 + 7*t


class TrainablePolynomialModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]

        return self.a * (x**3 + y**3 + z**3 + t)


class AnalyticalHeatModel(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha
        self.kx = 2.0
        self.ky = 3.0
        self.kz = 4.0

    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]

        decay = torch.exp(
            -self.alpha
            * (self.kx**2 + self.ky**2 + self.kz**2)
            * t
        )

        return (
            decay
            * torch.sin(self.kx * x)
            * torch.sin(self.ky * y)
            * torch.sin(self.kz * z)
        )


def test_second_derivative_values():
    model = PolynomialModel()

    inputs = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 4.0, 5.0],
        [3.0, 4.0, 5.0, 6.0],
    ])

    derivatives = compute_second_derivatives(model, inputs)

    expected = {
        "T_xx": 6 * inputs[:, 0:1],
        "T_yy": torch.full((3, 1), 4.0),
        "T_zz": 60 * inputs[:, 2:3] ** 2,
    }

    for name in expected:
        assert torch.allclose(
            derivatives[name],
            expected[name],
            atol=1e-6,
        )


@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_second_derivative_shapes_and_finite_values(batch_size):
    model = PolynomialModel()
    inputs = torch.rand(batch_size, 4)

    derivatives = compute_second_derivatives(model, inputs)

    assert set(derivatives) == {"T_xx", "T_yy", "T_zz"}

    for derivative in derivatives.values():
        assert derivative.shape == (batch_size, 1)
        assert torch.isfinite(derivative).all()


def test_second_derivative_gradient_propagation():
    model = TrainablePolynomialModel()
    inputs = torch.rand(10, 4)

    derivatives = compute_second_derivatives(
        model,
        inputs,
        create_graph=True,
    )

    loss = sum(value.square().mean() for value in derivatives.values())
    loss.backward()

    assert model.a.grad is not None
    assert torch.isfinite(model.a.grad)
    assert model.a.grad.abs() > 0


def test_second_derivatives_without_graph():
    model = PolynomialModel()
    inputs = torch.rand(5, 4)

    derivatives = compute_second_derivatives(
        model,
        inputs,
        create_graph=False,
    )

    for derivative in derivatives.values():
        assert not derivative.requires_grad


def test_linear_model_second_derivatives_are_zero():
    class LinearModel(nn.Module):
        def forward(self, inputs):
            return inputs.sum(dim=1, keepdim=True)

    derivatives = compute_second_derivatives(
        LinearModel(),
        torch.rand(5, 4),
    )

    for derivative in derivatives.values():
        assert torch.allclose(derivative, torch.zeros_like(derivative))


def test_pde_residual_calculation():
    model = PolynomialModel()
    inputs = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 4.0, 5.0],
    ])

    residual = compute_pde_residual(model, inputs, ALPHA)

    expected = (
        torch.full((2, 1), 7.0)
        - ALPHA * (
            6 * inputs[:, 0:1]
            + 4.0
            + 60 * inputs[:, 2:3] ** 2
        )
    )

    assert torch.allclose(residual, expected, atol=1e-6)


@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_analytical_heat_solution_has_zero_residual(batch_size):
    model = AnalyticalHeatModel(ALPHA).double()

    inputs = torch.rand(batch_size, 4, dtype=torch.float64)

    inputs[:, 0] *= 0.05
    inputs[:, 1] *= 0.01
    inputs[:, 2] *= 0.1
    inputs[:, 3] *= 10.0

    residual = compute_pde_residual(model, inputs, ALPHA)

    assert residual.shape == (batch_size, 1)
    assert torch.isfinite(residual).all()
    assert torch.allclose(
        residual,
        torch.zeros_like(residual),
        atol=1e-10,
        rtol=1e-8,
    )


def test_pde_residual_gradient_propagation():
    model = TrainablePolynomialModel()
    inputs = torch.rand(10, 4)

    residual = compute_pde_residual(
        model,
        inputs,
        ALPHA,
        create_graph=True,
    )

    loss = residual.square().mean()
    loss.backward()

    assert model.a.grad is not None
    assert torch.isfinite(model.a.grad)
    assert model.a.grad.abs() > 0


def test_pde_residual_without_graph():
    model = PolynomialModel()
    inputs = torch.rand(5, 4)

    residual = compute_pde_residual(
        model,
        inputs,
        ALPHA,
        create_graph=False,
    )

    assert not residual.requires_grad


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_invalid_alpha_values(alpha):
    with pytest.raises(ValueError):
        compute_pde_residual(PolynomialModel(), torch.rand(5, 4), alpha)


@pytest.mark.parametrize("alpha", [True, "invalid", None])
def test_invalid_alpha_types(alpha):
    with pytest.raises(TypeError):
        compute_pde_residual(PolynomialModel(), torch.rand(5, 4), alpha)


def test_invalid_input_shape():
    with pytest.raises(ValueError):
        compute_second_derivatives(PolynomialModel(), torch.rand(5, 3))


def test_integer_inputs():
    inputs = torch.ones(5, 4, dtype=torch.int64)

    with pytest.raises(TypeError):
        compute_second_derivatives(PolynomialModel(), inputs)


def test_invalid_model_output_shape():
    class InvalidModel(nn.Module):
        def forward(self, inputs):
            return inputs[:, 0]

    with pytest.raises(ValueError):
        compute_second_derivatives(InvalidModel(), torch.rand(5, 4))


def test_first_derivative_api_remains_compatible():
    model = PolynomialModel()
    inputs = torch.rand(5, 4)

    derivatives = compute_first_derivatives(model, inputs)

    assert set(derivatives) == {"T_x", "T_y", "T_z", "T_t"}
    assert all(value.shape == (5, 1) for value in derivatives.values())
