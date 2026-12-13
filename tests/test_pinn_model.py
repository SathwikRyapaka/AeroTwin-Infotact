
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
