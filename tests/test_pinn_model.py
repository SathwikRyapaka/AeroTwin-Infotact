
import torch
import pytest
from models.pinn_model import PINN


@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_forward_pass_shape(batch_size):
    model = PINN()

    inputs = torch.randn(batch_size, 4)

    predictions = model(inputs)

    assert predictions.shape == (batch_size, 1)

@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_forward_pass_finite_output(batch_size):
    model = PINN()

    inputs = torch.randn(batch_size, 4)

    predictions = model(inputs)

    assert torch.isfinite(predictions).all()


def test_input_gradient_flow():
    model = PINN()

    inputs = torch.randn(3, 4, requires_grad=True)

    predictions = model(inputs)

    loss = predictions.sum()

    loss.backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()


def test_model_parameter_gradients():
    model = PINN()

    inputs = torch.randn(3, 4)

    predictions = model(inputs)

    loss = predictions.square().mean()

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
