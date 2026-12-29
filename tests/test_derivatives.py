
import torch
import torch.nn as nn
import pytest

from models.derivatives import compute_first_derivatives


class AnalyticalModel(nn.Module):
    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]

        temperature = x**2 + 3*y + 4*z**2 + 5*t

        return temperature


def test_first_derivative_values_and_coordinate_association():
    model = AnalyticalModel()

    inputs = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 4.0, 5.0],
        [3.0, 4.0, 5.0, 6.0],
    ])

    derivatives = compute_first_derivatives(model, inputs)

    expected = {
        "T_x": torch.tensor([[2.0], [4.0], [6.0]]),
        "T_y": torch.tensor([[3.0], [3.0], [3.0]]),
        "T_z": torch.tensor([[24.0], [32.0], [40.0]]),
        "T_t": torch.tensor([[5.0], [5.0], [5.0]]),
    }

    for name in expected:
        assert torch.allclose(
            derivatives[name],
            expected[name],
            atol=1e-6,
        )

@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_derivative_shapes_and_finite_values(batch_size):
    model = AnalyticalModel()

    inputs = torch.rand(batch_size, 4)

    derivatives = compute_first_derivatives(model, inputs)

    assert set(derivatives.keys()) == {"T_x", "T_y", "T_z", "T_t"}

    for derivative in derivatives.values():
        assert derivative.shape == (batch_size, 1)
        assert torch.isfinite(derivative).all()

class TrainableAnalyticalModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(3.0))
        self.c = nn.Parameter(torch.tensor(4.0))
        self.d = nn.Parameter(torch.tensor(5.0))

    def forward(self, inputs):
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]

        return self.a*x**2 + self.b*y + self.c*z**2 + self.d*t

def test_gradient_propagation_with_create_graph():
    model = TrainableAnalyticalModel()

    inputs = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 4.0, 5.0],
        [3.0, 4.0, 5.0, 6.0],
    ])

    derivatives = compute_first_derivatives(
        model,
        inputs,
        create_graph=True,
    )

    loss = sum(torch.mean(derivative**2) for derivative in derivatives.values())

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.any(parameter.grad != 0)

def test_no_gradient_propagation_with_create_graph_false():
    model = TrainableAnalyticalModel()

    inputs = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 4.0, 5.0],
    ])

    derivatives = compute_first_derivatives(
        model,
        inputs,
        create_graph=False,
    )

    for derivative in derivatives.values():
        assert not derivative.requires_grad

    loss = sum(torch.mean(derivative**2) for derivative in derivatives.values())

    with pytest.raises(RuntimeError):
        loss.backward()
def test_invalid_input_shape():
    model = AnalyticalModel()

    invalid_inputs = torch.rand(5, 3)

    with pytest.raises(ValueError):
        compute_first_derivatives(model, invalid_inputs)


def test_integer_input_raises_type_error():
    model = AnalyticalModel()

    invalid_inputs = torch.tensor([
        [1, 2, 3, 4],
        [2, 3, 4, 5],
    ])

    with pytest.raises(TypeError):
        compute_first_derivatives(model, invalid_inputs)


def test_invalid_model_output_shape():
    class InvalidOutputModel(nn.Module):
        def forward(self, inputs):
            return inputs[:, 0]

    model = InvalidOutputModel()
    inputs = torch.rand(5, 4)

    with pytest.raises(ValueError):
        compute_first_derivatives(model, inputs)