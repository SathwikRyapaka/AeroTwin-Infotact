"""Focused mathematical and autograd tests for models/losses_v03.py."""

import pytest
import torch
import torch.nn as nn

from models.derivatives import compute_first_derivatives, compute_second_derivatives
from models.losses_v03 import (
    ConductivityParameters,
    compute_all_derivatives,
    compute_boundary_loss_v03,
    compute_composite_loss_v03,
    compute_nondimensional_coefficients,
    compute_pde_loss_v03,
    compute_pde_residual_v03,
    compute_robin_residual_v03,
    cp_of_T,
    denormalize_temperature_v03,
    k_of_T,
    normalize_inputs_v03,
    normalize_temperature_v03,
)
from models.pinn_model import PINN


SCALING = {
    "L_ref_m": 0.01,
    "t_ref_s": 10.0,
    "T_ref_K": 1000.0,
    "T_offset_K": 300.0,
}
K0, K1 = 11.4, 0.016
CP0, CP1 = 435.0, 0.20
RHO = 8190.0


class QuadraticNDModel(nn.Module):
    """T*(x*, y*, z*, t*) = 0.2*t* + x*^2 + 2*y*^2 + 3*z*^2."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x, y, z, t = inputs[:, 0:1], inputs[:, 1:2], inputs[:, 2:3], inputs[:, 3:4]
        return 0.2 * t + x ** 2 + 2.0 * y ** 2 + 3.0 * z ** 2


class LinearNDModel(nn.Module):
    """T*(x*, y*, z*, t*) = 0.3*x* - 0.2*y* + 0.5*z* + 0.1*t* + 0.4."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x, y, z, t = inputs[:, 0:1], inputs[:, 1:2], inputs[:, 2:3], inputs[:, 3:4]
        return 0.3 * x - 0.2 * y + 0.5 * z + 0.1 * t + 0.4


def test_nondimensional_coefficients_match_derivation():
    coeffs = compute_nondimensional_coefficients(K0, K1, CP0, CP1, RHO, SCALING)

    expected_a = 114.0 / 356.265
    expected_b = 160.0 / 356.265
    expected_c = 200.0 / 435.0

    assert float(coeffs["a"].item()) == pytest.approx(expected_a, rel=1e-6)
    assert float(coeffs["b"].item()) == pytest.approx(expected_b, rel=1e-6)
    assert float(coeffs["c"].item()) == pytest.approx(expected_c, rel=1e-6)

    # Confirm rounding relation to a≈0.32, b≈0.45, c≈0.46
    assert round(float(coeffs["a"].item()), 2) == 0.32
    assert round(float(coeffs["b"].item()), 2) == 0.45
    assert round(float(coeffs["c"].item()), 2) == 0.46


def test_isotropic_scaling_and_temperature_roundtrip():
    inputs = torch.tensor([[0.01, 0.02, 0.05, 10.0]])
    nd = normalize_inputs_v03(inputs, SCALING)
    assert torch.allclose(nd, torch.tensor([[1.0, 2.0, 5.0, 1.0]]))

    temps_k = torch.tensor([[300.0], [800.0], [1300.0]])
    temps_nd = normalize_temperature_v03(temps_k, SCALING)
    assert torch.allclose(temps_nd, torch.tensor([[0.0], [0.5], [1.0]]))
    assert torch.allclose(denormalize_temperature_v03(temps_nd, SCALING), temps_k)


def test_compute_all_derivatives_matches_v01_helpers():
    torch.manual_seed(0)
    model = PINN(in_features=4, hidden_dim=16, num_hidden_layers=2, out_features=1, activation="tanh")
    inputs = torch.rand(12, 4, dtype=torch.float64)
    model = model.double()

    single = compute_all_derivatives(model, inputs, create_graph=True)
    first = compute_first_derivatives(model, inputs, create_graph=True)
    second = compute_second_derivatives(model, inputs, create_graph=True)

    assert torch.allclose(single["T"], model(inputs), atol=1e-12)
    for k in ("T_x", "T_y", "T_z", "T_t"):
        assert torch.allclose(single[k], first[k], atol=1e-10)
    for k in ("T_xx", "T_yy", "T_zz"):
        assert torch.allclose(single[k], second[k], atol=1e-10)


def test_pde_residual_matches_si_strong_form_with_k1_grad_squared():
    model = QuadraticNDModel()
    inputs_si = torch.tensor(
        [[0.01, 0.005, 0.02, 3.0], [0.02, -0.002, 0.01, 5.0]],
        dtype=torch.float64,
    )

    res_nd = compute_pde_residual_v03(
        model, inputs_si, K0, K1, CP0, CP1, RHO, SCALING, create_graph=True
    )

    # Independent SI calculation from exact analytic derivatives
    xs, ys, zs, ts = (inputs_si[:, 0:1] / 0.01, inputs_si[:, 1:2] / 0.01,
                      inputs_si[:, 2:3] / 0.01, inputs_si[:, 3:4] / 10.0)
    T_nd = 0.2 * ts + xs ** 2 + 2.0 * ys ** 2 + 3.0 * zs ** 2
    T_k = 300.0 + 1000.0 * T_nd

    T_t_si = 0.2 * (1000.0 / 10.0)
    T_x_si = (2.0 * xs) * (1000.0 / 0.01)
    T_y_si = (4.0 * ys) * (1000.0 / 0.01)
    T_z_si = (6.0 * zs) * (1000.0 / 0.01)
    lap_si = (2.0 + 4.0 + 6.0) * (1000.0 / (0.01 ** 2))
    grad_sq_si = T_x_si ** 2 + T_y_si ** 2 + T_z_si ** 2

    res_si = RHO * cp_of_T(T_k, CP0, CP1) * T_t_si - (
        k_of_T(T_k, K0, K1) * lap_si + K1 * grad_sq_si
    )
    expected_nd = res_si / (RHO * CP0 * 1000.0 / 10.0)

    assert torch.allclose(res_nd, expected_nd, rtol=1e-10, atol=1e-10)

    # Verify dropping K1*|grad T|^2 changes the residual substantially.
    res_no_k1 = compute_pde_residual_v03(
        model, inputs_si, K0, 0.0, CP0, CP1, RHO, SCALING, create_graph=True
    )
    assert not torch.allclose(res_nd, res_no_k1)


def test_robin_residual_matches_si_and_flips_with_normal():
    model = LinearNDModel()
    inputs_si = torch.tensor([[0.01, 0.002, 0.05, 2.0]], dtype=torch.float64)
    normals = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64) / (3.0 ** 0.5)
    h = torch.tensor([[1500.0]], dtype=torch.float64)
    T_gas = torch.tensor([[1200.0]], dtype=torch.float64)

    res_nd = compute_robin_residual_v03(
        model, inputs_si, normals, h, T_gas, K0, K1, SCALING, k0_ref=K0
    )

    nd = normalize_inputs_v03(inputs_si, SCALING)
    T_nd = model(nd)
    T_k = 300.0 + 1000.0 * T_nd
    grad_si = torch.tensor([[0.3, -0.2, 0.5]], dtype=torch.float64) * (1000.0 / 0.01)
    dT_dn_si = (grad_si * normals).sum(dim=1, keepdim=True)
    res_si = k_of_T(T_k, K0, K1) * dT_dn_si + h * (T_k - T_gas)
    expected_nd = res_si * (0.01 / (K0 * 1000.0))

    assert torch.allclose(res_nd, expected_nd, rtol=1e-10, atol=1e-10)

    # Normal reversal flips the conductive component only.
    res_neg = compute_robin_residual_v03(
        model, inputs_si, -normals, h, T_gas, K0, K1, SCALING, k0_ref=K0
    )
    conv_only = (h * 0.01 / K0) * (T_nd - (T_gas - 300.0) / 1000.0)
    assert torch.allclose((res_nd + res_neg) * 0.5, conv_only, rtol=1e-10, atol=1e-10)


def test_trainable_k0_k1_receive_gradients_from_both_pde_and_bc():
    torch.manual_seed(7)
    model = PINN(in_features=4, hidden_dim=16, num_hidden_layers=2, out_features=1, activation="tanh")
    phys = ConductivityParameters(k0_init=8.0, k1_init=0.03, trainable_k0=True, trainable_k1=True)

    inputs = torch.tensor(
        [[0.01, 0.002, 0.05, 2.0], [0.02, -0.001, 0.06, 4.0]],
        dtype=torch.float32,
    )
    normals = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    h = torch.tensor([[1200.0], [1800.0]], dtype=torch.float32)
    T_gas = torch.tensor([[1100.0], [1300.0]], dtype=torch.float32)

    # PDE gradients alone
    k0, k1 = phys()
    pde_loss = compute_pde_loss_v03(model, inputs, k0, k1, CP0, CP1, RHO, SCALING)
    pde_loss.backward()
    assert phys.log_k0_ratio.grad is not None and phys.log_k0_ratio.grad.abs() > 0
    assert phys.log_k1_ratio.grad is not None and phys.log_k1_ratio.grad.abs() > 0

    phys.zero_grad(set_to_none=True)

    # Robin BC gradients alone
    k0, k1 = phys()
    bc_loss = compute_boundary_loss_v03(model, inputs, normals, h, T_gas, k0, k1, SCALING, k0_ref=K0)
    bc_loss.backward()
    assert phys.log_k0_ratio.grad is not None and phys.log_k0_ratio.grad.abs() > 0
    assert phys.log_k1_ratio.grad is not None and phys.log_k1_ratio.grad.abs() > 0


def test_composite_loss_structure_weighted_sum_and_mean_invariance():
    torch.manual_seed(42)
    model = PINN(in_features=4, hidden_dim=16, num_hidden_layers=2, out_features=1, activation="tanh")
    phys = ConductivityParameters(k0_init=K0, k1_init=K1, trainable_k0=True, trainable_k1=True)

    batch = {
        "collocation": {"inputs": torch.rand(6, 4) * torch.tensor([0.04, 0.005, 0.08, 8.0]), "targets": None},
        "surface": {
            "inputs": torch.rand(5, 4) * torch.tensor([0.04, 0.005, 0.08, 8.0]),
            "targets": None,
            "normals": torch.tensor([[1.0, 0.0, 0.0]] * 5),
            "h": torch.full((5, 1), 1200.0),
            "T_gas": torch.full((5, 1), 1100.0),
        },
        "initial": {
            "inputs": torch.rand(4, 4) * torch.tensor([0.04, 0.005, 0.08, 0.0]),
            "targets": torch.full((4, 1), 300.0),
        },
        "sensors": {
            "inputs": torch.rand(4, 4) * torch.tensor([0.04, 0.005, 0.08, 8.0]),
            "targets": torch.full((4, 1), 500.0),
        },
    }
    weights = {"data": 5.0, "pde": 1.0, "boundary": 3.0, "initial": 2.0}
    k0, k1 = phys()
    out = compute_composite_loss_v03(model, batch, k0, k1, CP0, CP1, RHO, SCALING, k0_ref=K0, weights=weights)

    assert set(out.keys()) == {"total", "data", "pde", "boundary", "initial"}
    expected_total = (
        5.0 * out["data"] + 1.0 * out["pde"] + 3.0 * out["boundary"] + 2.0 * out["initial"]
    )
    assert torch.allclose(out["total"], expected_total)

    # Mean invariance: duplicating every row leaves all losses unchanged.
    batch_dup = {
        g: {
            k: (torch.cat([v, v], dim=0) if isinstance(v, torch.Tensor) else v)
            for k, v in d.items()
        }
        for g, d in batch.items()
    }
    out_dup = compute_composite_loss_v03(model, batch_dup, k0, k1, CP0, CP1, RHO, SCALING, k0_ref=K0, weights=weights)
    for key in out:
        assert torch.allclose(out[key], out_dup[key], rtol=1e-6, atol=1e-6)
