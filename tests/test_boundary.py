import pytest
import torch
import torch.nn as nn

from models.boundary import compute_boundary_residual


class LinearTemperatureModel(nn.Module):
    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]

        return 2 * x + 3 * y + 4 * z + 5 * t + 10


class TrainableTemperatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(2.0))

    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]

        return self.a * x**2 + y + z + t


@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_boundary_residual_batch_shapes(batch_size):
    model = LinearTemperatureModel()

    inputs = torch.rand(batch_size, 4)
    normals = torch.zeros(batch_size, 3)
    normals[:, 0] = 1.0

    residual = compute_boundary_residual(
        model, inputs, normals, 2.0, 3.0, 20.0
    )

    assert residual.shape == (batch_size, 1)
    assert torch.isfinite(residual).all()


def test_analytical_boundary_residual():
    model = LinearTemperatureModel()

    inputs = torch.tensor([
        [1.0, 2.0, 3.0, 0.5],
        [2.0, 1.0, 1.0, 0.2],
        [1.0, 1.0, 2.0, 0.3],
    ])

    normals = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    k = 2.0
    h = 3.0
    T_inf = 20.0

    residual = compute_boundary_residual(
        model, inputs, normals, k, h, T_inf
    )

    temperature = model(inputs)

    expected = torch.tensor([
        [-k * 2.0 - h * (temperature[0, 0] - T_inf)],
        [-k * 3.0 - h * (temperature[1, 0] - T_inf)],
        [-k * 4.0 - h * (temperature[2, 0] - T_inf)],
    ])

    assert torch.allclose(residual, expected)


def test_diagonal_unit_normal():
    model = LinearTemperatureModel()

    inputs = torch.tensor([[1.0, 2.0, 3.0, 0.5]])

    normals = torch.tensor([
        [1.0, 1.0, 1.0]
    ]) / (3.0 ** 0.5)

    residual = compute_boundary_residual(
        model, inputs, normals, 2.0, 3.0, 20.0
    )

    temperature = model(inputs)

    expected = (
        -2.0 * (2.0 + 3.0 + 4.0) / (3.0 ** 0.5)
        - 3.0 * (temperature - 20.0)
    )

    assert torch.allclose(residual, expected)


def test_outward_normal_sign():
    model = LinearTemperatureModel()

    inputs = torch.tensor([[1.0, 1.0, 1.0, 1.0]])

    positive_normal = torch.tensor([[1.0, 0.0, 0.0]])
    negative_normal = torch.tensor([[-1.0, 0.0, 0.0]])

    positive_residual = compute_boundary_residual(
        model, inputs, positive_normal, 2.0, 3.0, 20.0
    )

    negative_residual = compute_boundary_residual(
        model, inputs, negative_normal, 2.0, 3.0, 20.0
    )

    assert torch.allclose(
        negative_residual - positive_residual,
        torch.tensor([[8.0]]),
    )


def test_gradient_propagation():
    model = TrainableTemperatureModel()

    inputs = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    normals = torch.tensor([[1.0, 0.0, 0.0]])

    residual = compute_boundary_residual(
        model, inputs, normals, 2.0, 3.0, 0.0,
        create_graph=True,
    )

    residual.square().mean().backward()

    assert model.a.grad is not None
    assert torch.isfinite(model.a.grad)
    assert model.a.grad.abs() > 0


def test_boundary_residual_without_graph():
    model = LinearTemperatureModel()

    inputs = torch.rand(3, 4)
    normals = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    residual = compute_boundary_residual(
        model, inputs, normals, 2.0, 3.0, 20.0,
        create_graph=False,
    )

    assert residual.shape == (3, 1)
    assert torch.isfinite(residual).all()


def test_float64_inputs():
    model = LinearTemperatureModel().double()

    inputs = torch.rand(3, 4, dtype=torch.float64)
    normals = torch.tensor(
        [[1.0, 0.0, 0.0]] * 3,
        dtype=torch.float64,
    )

    residual = compute_boundary_residual(
        model, inputs, normals, 2.0, 3.0, 20.0
    )

    assert residual.dtype == torch.float64


def test_invalid_input_shape():
    model = LinearTemperatureModel()

    with pytest.raises(ValueError):
        compute_boundary_residual(
            model, torch.rand(3, 5), torch.rand(3, 3),
            2.0, 3.0, 20.0,
        )


def test_integer_inputs():
    model = LinearTemperatureModel()

    with pytest.raises(TypeError):
        compute_boundary_residual(
            model, torch.ones(3, 4, dtype=torch.int64),
            torch.tensor([[1.0, 0.0, 0.0]] * 3),
            2.0, 3.0, 20.0,
        )


def test_invalid_normal_type():
    model = LinearTemperatureModel()

    with pytest.raises(TypeError):
        compute_boundary_residual(
            model, torch.rand(3, 4), [[1.0, 0.0, 0.0]] * 3,
            2.0, 3.0, 20.0,
        )


def test_invalid_normal_shape():
    model = LinearTemperatureModel()

    with pytest.raises(ValueError):
        compute_boundary_residual(
            model, torch.rand(3, 4), torch.rand(3, 2),
            2.0, 3.0, 20.0,
        )


def test_integer_normals():
    model = LinearTemperatureModel()

    with pytest.raises(TypeError):
        compute_boundary_residual(
            model, torch.rand(3, 4),
            torch.ones(3, 3, dtype=torch.int64),
            2.0, 3.0, 20.0,
        )


def test_normal_dtype_mismatch():
    model = LinearTemperatureModel()

    with pytest.raises(TypeError):
        compute_boundary_residual(
            model,
            torch.rand(3, 4, dtype=torch.float32),
            torch.ones(3, 3, dtype=torch.float64),
            2.0, 3.0, 20.0,
        )


@pytest.mark.parametrize("normals", [
    torch.tensor([[0.0, 0.0, 0.0]]),
    torch.tensor([[2.0, 0.0, 0.0]]),
    torch.tensor([[float("nan"), 0.0, 0.0]]),
    torch.tensor([[float("inf"), 0.0, 0.0]]),
])
def test_invalid_normals(normals):
    model = LinearTemperatureModel()

    with pytest.raises(ValueError):
        compute_boundary_residual(
            model, torch.rand(1, 4), normals,
            2.0, 3.0, 20.0,
        )


@pytest.mark.parametrize("k", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_conductivity_values(k):
    model = LinearTemperatureModel()

    with pytest.raises(ValueError):
        compute_boundary_residual(
            model, torch.rand(1, 4),
            torch.tensor([[1.0, 0.0, 0.0]]),
            k, 3.0, 20.0,
        )


@pytest.mark.parametrize("h", [-1.0, float("inf"), float("nan")])
def test_invalid_convection_values(h):
    model = LinearTemperatureModel()

    with pytest.raises(ValueError):
        compute_boundary_residual(
            model, torch.rand(1, 4),
            torch.tensor([[1.0, 0.0, 0.0]]),
            2.0, h, 20.0,
        )


@pytest.mark.parametrize("parameter", ["k", "h", "T_inf"])
def test_invalid_parameter_types(parameter):
    model = LinearTemperatureModel()

    values = {"k": 2.0, "h": 3.0, "T_inf": 20.0}
    values[parameter] = True

    with pytest.raises(TypeError):
        compute_boundary_residual(
            model, torch.rand(1, 4),
            torch.tensor([[1.0, 0.0, 0.0]]),
            values["k"], values["h"], values["T_inf"],
        )


@pytest.mark.parametrize("h", [0.0, 1.0, 10.0])
def test_non_negative_convection_coefficient(h):
    model = LinearTemperatureModel()

    residual = compute_boundary_residual(
        model,
        torch.rand(1, 4),
        torch.tensor([[1.0, 0.0, 0.0]]),
        2.0, h, 20.0,
    )

    assert residual.shape == (1, 1)
    assert torch.isfinite(residual).all()
