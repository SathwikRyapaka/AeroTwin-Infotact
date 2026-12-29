"""Unit tests for the Day 16 v0.3 InversePINN architecture."""

import math

import pytest
import torch

from backend.ml.models.inverse_pinn import InversePINN


def test_inverse_pinn_forward_shape_and_defaults():
    model = InversePINN()
    inputs = torch.randn(12, 4, dtype=torch.float32)
    outputs = model(inputs)

    assert outputs.shape == (12, 1)
    assert torch.isfinite(outputs).all()
    assert model.model_config == {
        "in_features": 4,
        "hidden_dim": 128,
        "num_hidden_layers": 4,
        "out_features": 1,
        "activation": "tanh",
    }

    k0, k1 = model.get_conductivity()
    assert math.isclose(float(k0.item()), 11.4, rel_tol=1e-6)
    assert math.isclose(float(k1.item()), 0.016, rel_tol=1e-6)


def test_inverse_pinn_joint_gradients_and_positivity():
    torch.manual_seed(0)
    model = InversePINN(hidden_dim=16, num_hidden_layers=2, k0_init=10.0, k1_init=0.01)

    x = torch.randn(8, 4, dtype=torch.float32, requires_grad=True)
    t_star = model(x)
    grad_t = torch.autograd.grad(
        t_star,
        x,
        grad_outputs=torch.ones_like(t_star),
        create_graph=True,
    )[0]
    k0, k1 = model.get_conductivity()

    # Synthetic nonlinear residual coupling network derivatives with both K0 and K1.
    residual = grad_t[:, 3:4] - (k0 + k1 * 1000.0 * t_star) * grad_t[:, 0:1]
    loss = (residual**2).mean()
    loss.backward()

    net_grads = [p.grad for p in model.network_parameters()]
    phys_grads = [p.grad for p in model.physics_parameters()]
    assert len(phys_grads) == 2
    assert all(g is not None and torch.isfinite(g).all() for g in net_grads)
    assert all(g is not None and torch.isfinite(g).all() for g in phys_grads)
    assert any(g.abs().sum().item() > 0.0 for g in net_grads)
    assert all(g.abs().item() > 0.0 for g in phys_grads)

    with torch.no_grad():
        model.physics_params.log_k0_ratio.fill_(-5.0)
        model.physics_params.log_k1_ratio.fill_(-5.0)
    assert model.k0.item() > 0.0
    assert model.k1.item() > 0.0


def test_inverse_pinn_trainable_flags_and_parameter_groups():
    frozen = InversePINN(hidden_dim=8, num_hidden_layers=1, trainable_k0=False, trainable_k1=False)
    assert frozen.physics_parameters() == []
    named = dict(frozen.named_parameters())
    assert "physics_params.log_k0_ratio" not in named
    assert "physics_params.log_k1_ratio" not in named
    frozen_groups = frozen.parameter_groups(lr=1e-3, lr_phys=None)
    assert len(frozen_groups) == 1
    assert frozen_groups[0]["lr"] == 1e-3

    k0_only = InversePINN(hidden_dim=8, num_hidden_layers=1, trainable_k0=True, trainable_k1=False)
    assert len(k0_only.physics_parameters()) == 1
    assert "physics_params.log_k0_ratio" in dict(k0_only.named_parameters())
    assert "physics_params.log_k1_ratio" not in dict(k0_only.named_parameters())

    both = InversePINN(hidden_dim=8, num_hidden_layers=1, trainable_k0=True, trainable_k1=True)
    net_ids = {id(p) for p in both.network_parameters()}
    phys_ids = {id(p) for p in both.physics_parameters()}
    assert net_ids.isdisjoint(phys_ids)
    groups = both.parameter_groups(lr=2e-3, lr_phys=5e-3)
    assert len(groups) == 2
    assert groups[0]["lr"] == 2e-3
    assert groups[1]["lr"] == 5e-3


def test_inverse_pinn_from_checkpoint_dict_roundtrip_and_mode_override():
    torch.manual_seed(7)
    src = InversePINN(
        hidden_dim=16,
        num_hidden_layers=2,
        k0_init=9.0,
        k1_init=0.012,
        trainable_k0=False,
        trainable_k1=False,
    )
    checkpoint = {
        "schema_version": "pinn-v0.3",
        "model_state_dict": src.model.state_dict(),
        "model_config": dict(src.model_config),
        "physics_state_dict": src.physics_params.state_dict(),
        "k0_init": 9.0,
        "k1_init": 0.012,
        "mode": "forward",
    }

    # Default preserves forward mode from checkpoint.
    restored_fwd = InversePINN.from_checkpoint_dict(checkpoint)
    assert restored_fwd.physics_parameters() == []

    # Explicit override promotes loaded conductivity buffers to trainable parameters.
    restored_inv = InversePINN.from_checkpoint_dict(
        checkpoint, trainable_k0=True, trainable_k1=True
    )
    assert len(restored_inv.physics_parameters()) == 2
    assert all(p.requires_grad for p in restored_inv.physics_parameters())

    x = torch.randn(5, 4, dtype=torch.float32)
    torch.testing.assert_close(restored_inv(x), src(x))
    summary = restored_inv.conductivity_summary()
    assert math.isclose(summary["K0"], 9.0, rel_tol=1e-6)
    assert math.isclose(summary["K1"], 0.012, rel_tol=1e-6)
    assert summary["trainable_k0"] is True
    assert summary["trainable_k1"] is True


def test_inverse_pinn_invalid_learning_rates_raise():
    model = InversePINN(hidden_dim=8, num_hidden_layers=1)
    with pytest.raises(ValueError):
        model.parameter_groups(lr=0.0)
    with pytest.raises(ValueError):
        model.parameter_groups(lr=1e-3, lr_phys=-0.1)
    with pytest.raises(ValueError):
        model.parameter_groups(lr=1e-3, lr_phys=None)
    with pytest.raises(TypeError):
        model.parameter_groups(lr=True)
