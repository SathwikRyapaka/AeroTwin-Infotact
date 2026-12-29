"""Isolated Physics-Informed Neural Network (PINN) losses and physics for AeroTwin dataset v0.3.

Governing equations (SI units: x, y, z in m, t in s, T in K):
    k(T)  = K0  + K1  * (T - T_offset)
    cp(T) = CP0 + CP1 * (T - T_offset)
    PDE:  rho * cp(T) * T_t = k(T) * (T_xx + T_yy + T_zz) + K1 * (T_x^2 + T_y^2 + T_z^2)
    BC:   k(T) * (grad T . n) + h * (T - T_gas) = 0   (n = outward unit normal)

Nondimensional variables (uniform common length L_ref on all three spatial axes):
    x* = x / L_ref,  y* = y / L_ref,  z* = z / L_ref,  t* = t / t_ref
    T* = (T - T_offset) / T_ref   =>   T = T_offset + T_ref * T*

Nondimensional coefficients (computed dynamically from material parameters):
    a = K0 * t_ref / (rho * CP0 * L_ref^2)
    b = K1 * T_ref * t_ref / (rho * CP0 * L_ref^2)
    c = CP1 * T_ref / CP0

Nondimensional strong-form PDE residual:
    r_pde = (1 + c * T*) * T*_t* - [(a + b * T*) * lap*(T*) + b * |grad* T*|^2]

Nondimensional Robin convection BC residual (fixed K0_ref preserves O(1) scaling):
    r_bc  = ((K0 + K1 * T_ref * T*) / K0_ref) * (grad* T* . n)
            + (h * L_ref / K0_ref) * (T* - T*_gas)

Note: This module is intentionally isolated from v0.1 (`models/derivatives.py`,
`models/boundary.py`, `models/losses.py`) so all existing v0.1 behavior and tests
remain completely unchanged.
"""

from __future__ import annotations

import math
import numbers
from typing import Dict, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


ScalarOrTensor = Union[float, int, torch.Tensor]

SCALING_KEYS_V03 = ("L_ref_m", "t_ref_s", "T_ref_K", "T_offset_K")

DEFAULT_WEIGHTS_V03: Dict[str, float] = {
    "data": 10.0,
    "pde": 1.0,
    "boundary": 10.0,
    "initial": 10.0,
}

# Maps logical loss name -> (dataset group key, requires_targets, required_extra_keys)
LOSS_GROUPS_V03: Dict[str, Tuple[str, bool, Tuple[str, ...]]] = {
    "data": ("sensors", True, ()),
    "pde": ("collocation", False, ()),
    "boundary": ("surface", False, ("normals", "h", "T_gas")),
    "initial": ("initial", True, ()),
}


class ConductivityParameters(nn.Module):
    """Positivity-preserving parameterization for K0 and K1 (forward or inverse mode).

    In inverse mode, K0 = K0_init * exp(log_k0_ratio) and K1 = K1_init * exp(log_k1_ratio)
    so both conductivity parameters remain strictly positive while participating in
    both PDE and Robin boundary residuals within the same autograd graph.
    """

    def __init__(
        self,
        k0_init: float = 11.4,
        k1_init: float = 0.016,
        trainable_k0: bool = True,
        trainable_k1: bool = True,
    ) -> None:
        super().__init__()
        _validate_positive_python_real("k0_init", k0_init)
        _validate_positive_python_real("k1_init", k1_init)

        self.register_buffer("k0_init", torch.tensor(float(k0_init), dtype=torch.float32))
        self.register_buffer("k1_init", torch.tensor(float(k1_init), dtype=torch.float32))

        self.trainable_k0 = bool(trainable_k0)
        self.trainable_k1 = bool(trainable_k1)

        if self.trainable_k0:
            self.log_k0_ratio = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.register_buffer("log_k0_ratio", torch.zeros((), dtype=torch.float32))

        if self.trainable_k1:
            self.log_k1_ratio = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.register_buffer("log_k1_ratio", torch.zeros((), dtype=torch.float32))

    @property
    def k0(self) -> torch.Tensor:
        return self.k0_init * torch.exp(self.log_k0_ratio)

    @property
    def k1(self) -> torch.Tensor:
        return self.k1_init * torch.exp(self.log_k1_ratio)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.k0, self.k1


def _validate_positive_python_real(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number.")
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")


def _validate_scaling_v03(scaling: Mapping[str, float]) -> None:
    if not isinstance(scaling, Mapping):
        raise TypeError("scaling must be a mapping.")
    missing = [k for k in SCALING_KEYS_V03 if k not in scaling]
    if missing:
        raise ValueError(f"Missing v0.3 scaling keys: {missing}")

    for key in SCALING_KEYS_V03:
        value = scaling[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"{key} must be a real number.")
        if not math.isfinite(float(value)):
            raise ValueError(f"{key} must be finite.")
        if key != "T_offset_K" and float(value) <= 0.0:
            raise ValueError(f"{key} must be positive.")


def _validate_inputs(inputs: torch.Tensor, name: str = "inputs") -> None:
    if not isinstance(inputs, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError(f"{name} must have shape (batch_size, 4).")
    if inputs.shape[0] == 0:
        raise ValueError(f"{name} cannot be empty.")
    if not inputs.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype.")
    if not torch.isfinite(inputs).all():
        raise ValueError(f"{name} must contain finite values.")


def _validate_column_tensor(
    tensor: torch.Tensor,
    inputs: torch.Tensor,
    name: str,
    allow_negative: bool = True,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if tensor.shape != (inputs.shape[0], 1):
        raise ValueError(f"{name} must have shape ({inputs.shape[0]}, 1).")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype.")
    if tensor.dtype != inputs.dtype:
        raise TypeError(f"{name} and inputs must have the same dtype.")
    if tensor.device != inputs.device:
        raise ValueError(f"{name} and inputs must be on the same device.")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain finite values.")
    if not allow_negative and (tensor < 0).any():
        raise ValueError(f"{name} must be non-negative.")


def _validate_normals(normals: torch.Tensor, inputs: torch.Tensor) -> None:
    if not isinstance(normals, torch.Tensor):
        raise TypeError("normals must be a torch.Tensor.")
    if normals.shape != (inputs.shape[0], 3):
        raise ValueError(f"normals must have shape ({inputs.shape[0]}, 3).")
    if not normals.is_floating_point():
        raise TypeError("normals must have a floating-point dtype.")
    if normals.dtype != inputs.dtype:
        raise TypeError("normals and inputs must have the same dtype.")
    if normals.device != inputs.device:
        raise ValueError("normals and inputs must be on the same device.")
    if not torch.isfinite(normals).all():
        raise ValueError("normals must contain finite values.")

    magnitudes = torch.linalg.vector_norm(normals, ord=2, dim=1)
    if not torch.allclose(
        magnitudes,
        torch.ones_like(magnitudes),
        rtol=1e-4,
        atol=1e-4,
    ):
        raise ValueError("normals must be unit vectors.")


def _as_scalar_tensor(
    name: str,
    value: ScalarOrTensor,
    reference: torch.Tensor,
    *,
    allow_zero: bool = False,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise ValueError(f"{name} tensor must be a 0-D scalar.")
        if not value.is_floating_point():
            raise TypeError(f"{name} tensor must have a floating-point dtype.")
        tensor = value.to(device=reference.device, dtype=reference.dtype)
    elif isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number or scalar torch.Tensor.")
    else:
        tensor = reference.new_tensor(float(value))

    if not torch.isfinite(tensor):
        raise ValueError(f"{name} must be finite.")
    if allow_zero:
        if tensor < 0:
            raise ValueError(f"{name} must be non-negative.")
    else:
        if tensor <= 0:
            raise ValueError(f"{name} must be positive.")

    return tensor


def _validate_weights_v03(weights: Mapping[str, float]) -> None:
    if not isinstance(weights, Mapping):
        raise TypeError("weights must be a mapping.")
    missing = set(DEFAULT_WEIGHTS_V03) - set(weights)
    extra = set(weights) - set(DEFAULT_WEIGHTS_V03)
    if missing:
        raise ValueError(f"Missing loss weights: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected loss weights: {sorted(extra)}")
    for name, val in weights.items():
        if isinstance(val, bool) or not isinstance(val, numbers.Real):
            raise TypeError(f"{name} weight must be a real number.")
        if not math.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"{name} weight must be finite and non-negative.")


def normalize_inputs_v03(
    inputs: torch.Tensor,
    scaling: Mapping[str, float],
) -> torch.Tensor:
    """Isotropically scale (x, y, z) by one common L_ref_m and t by t_ref_s."""
    _validate_inputs(inputs)
    _validate_scaling_v03(scaling)

    L_ref = float(scaling["L_ref_m"])
    t_ref = float(scaling["t_ref_s"])
    scales = inputs.new_tensor([L_ref, L_ref, L_ref, t_ref])
    return inputs / scales


def normalize_temperature_v03(
    temperature_k: torch.Tensor,
    scaling: Mapping[str, float],
) -> torch.Tensor:
    """Map Kelvin temperature to T* = (T - T_offset_K) / T_ref_K."""
    _validate_scaling_v03(scaling)
    if not isinstance(temperature_k, torch.Tensor):
        raise TypeError("temperature_k must be a torch.Tensor.")
    if not temperature_k.is_floating_point():
        raise TypeError("temperature_k must have a floating-point dtype.")
    if not torch.isfinite(temperature_k).all():
        raise ValueError("temperature_k must contain finite values.")

    return (temperature_k - float(scaling["T_offset_K"])) / float(scaling["T_ref_K"])


def denormalize_temperature_v03(
    temperature_nd: torch.Tensor,
    scaling: Mapping[str, float],
) -> torch.Tensor:
    """Map nondimensional T* back to Kelvin: T = T_offset_K + T_ref_K * T*."""
    _validate_scaling_v03(scaling)
    if not isinstance(temperature_nd, torch.Tensor):
        raise TypeError("temperature_nd must be a torch.Tensor.")
    if not temperature_nd.is_floating_point():
        raise TypeError("temperature_nd must have a floating-point dtype.")
    if not torch.isfinite(temperature_nd).all():
        raise ValueError("temperature_nd must contain finite values.")

    return float(scaling["T_offset_K"]) + float(scaling["T_ref_K"]) * temperature_nd


def k_of_T(
    temperature_k: torch.Tensor,
    k0: ScalarOrTensor,
    k1: ScalarOrTensor,
    t_offset_k: float = 300.0,
) -> torch.Tensor:
    """Linear temperature-dependent thermal conductivity k(T) = K0 + K1*(T - T_offset)."""
    k0_t = _as_scalar_tensor("k0", k0, temperature_k)
    k1_t = _as_scalar_tensor("k1", k1, temperature_k, allow_zero=True)
    return k0_t + k1_t * (temperature_k - t_offset_k)


def cp_of_T(
    temperature_k: torch.Tensor,
    cp0: ScalarOrTensor,
    cp1: ScalarOrTensor,
    t_offset_k: float = 300.0,
) -> torch.Tensor:
    """Linear temperature-dependent specific heat cp(T) = CP0 + CP1*(T - T_offset)."""
    cp0_t = _as_scalar_tensor("cp0", cp0, temperature_k)
    cp1_t = _as_scalar_tensor("cp1", cp1, temperature_k, allow_zero=True)
    return cp0_t + cp1_t * (temperature_k - t_offset_k)


def compute_nondimensional_coefficients(
    k0: ScalarOrTensor,
    k1: ScalarOrTensor,
    cp0: ScalarOrTensor,
    cp1: ScalarOrTensor,
    rho: ScalarOrTensor,
    scaling: Mapping[str, float],
    reference: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute exact dimensionless PDE coefficients (a, b, c) preserving autograd.

    a = K0 * t_ref / (rho * CP0 * L_ref^2)
    b = K1 * T_ref * t_ref / (rho * CP0 * L_ref^2)
    c = CP1 * T_ref / CP0
    """
    _validate_scaling_v03(scaling)
    if reference is None:
        if isinstance(k0, torch.Tensor):
            reference = k0
        elif isinstance(k1, torch.Tensor):
            reference = k1
        else:
            reference = torch.tensor(0.0, dtype=torch.float32)

    k0_t = _as_scalar_tensor("k0", k0, reference)
    k1_t = _as_scalar_tensor("k1", k1, reference, allow_zero=True)
    cp0_t = _as_scalar_tensor("cp0", cp0, reference)
    cp1_t = _as_scalar_tensor("cp1", cp1, reference, allow_zero=True)
    rho_t = _as_scalar_tensor("rho", rho, reference)

    L_ref = float(scaling["L_ref_m"])
    t_ref = float(scaling["t_ref_s"])
    T_ref = float(scaling["T_ref_K"])

    denom = rho_t * cp0_t * (L_ref ** 2)
    a = k0_t * t_ref / denom
    b = k1_t * T_ref * t_ref / denom
    c = cp1_t * T_ref / cp0_t
    return {"a": a, "b": b, "c": c}


def compute_all_derivatives(
    model: nn.Module,
    inputs: torch.Tensor,
    create_graph: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute T, first derivatives, and diagonal second derivatives in ONE forward pass."""
    _validate_inputs(inputs)

    coordinates = inputs.detach().clone().requires_grad_(True)
    temperature = model(coordinates)

    if temperature.shape != (coordinates.shape[0], 1):
        raise ValueError("model output must have shape (batch_size, 1).")

    if not temperature.requires_grad:
        zeros = torch.zeros_like(temperature)
        return {
            "T": temperature,
            "T_x": zeros,
            "T_y": zeros,
            "T_z": zeros,
            "T_t": zeros,
            "T_xx": zeros,
            "T_yy": zeros,
            "T_zz": zeros,
        }

    first_grad = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
        allow_unused=True,
    )[0]

    if first_grad is None:
        zeros = torch.zeros_like(temperature)
        return {
            "T": temperature,
            "T_x": zeros,
            "T_y": zeros,
            "T_z": zeros,
            "T_t": zeros,
            "T_xx": zeros,
            "T_yy": zeros,
            "T_zz": zeros,
        }

    result: Dict[str, torch.Tensor] = {
        "T": temperature,
        "T_x": first_grad[:, 0:1],
        "T_y": first_grad[:, 1:2],
        "T_z": first_grad[:, 2:3],
        "T_t": first_grad[:, 3:4],
    }

    for idx, name in enumerate(("T_xx", "T_yy", "T_zz")):
        first_i = first_grad[:, idx:idx + 1]
        if not first_i.requires_grad:
            result[name] = torch.zeros_like(first_i)
            continue

        second_grad = torch.autograd.grad(
            outputs=first_i,
            inputs=coordinates,
            grad_outputs=torch.ones_like(first_i),
            create_graph=create_graph,
            retain_graph=create_graph or (idx < 2),
            allow_unused=True,
        )[0]

        if second_grad is None:
            result[name] = torch.zeros_like(first_i)
        else:
            result[name] = second_grad[:, idx:idx + 1]

    return result


def compute_pde_residual_v03(
    model: nn.Module,
    inputs: torch.Tensor,
    k0: ScalarOrTensor,
    k1: ScalarOrTensor,
    cp0: ScalarOrTensor,
    cp1: ScalarOrTensor,
    rho: ScalarOrTensor,
    scaling: Mapping[str, float],
    create_graph: bool = True,
) -> torch.Tensor:
    """Nondimensional strong-form nonlinear heat-conduction PDE residual.

    inputs are in physical SI units (m, m, m, s) and are isotropically normalized
    internally before calling `model`.
    """
    normalized_inputs = normalize_inputs_v03(inputs, scaling)
    d = compute_all_derivatives(model, normalized_inputs, create_graph=create_graph)
    coeffs = compute_nondimensional_coefficients(
        k0=k0,
        k1=k1,
        cp0=cp0,
        cp1=cp1,
        rho=rho,
        scaling=scaling,
        reference=normalized_inputs,
    )

    T_nd = d["T"]
    lap_nd = d["T_xx"] + d["T_yy"] + d["T_zz"]
    grad_sq_nd = d["T_x"] ** 2 + d["T_y"] ** 2 + d["T_z"] ** 2

    lhs = (1.0 + coeffs["c"] * T_nd) * d["T_t"]
    rhs = (coeffs["a"] + coeffs["b"] * T_nd) * lap_nd + coeffs["b"] * grad_sq_nd
    return lhs - rhs


def compute_robin_residual_v03(
    model: nn.Module,
    inputs: torch.Tensor,
    normals: torch.Tensor,
    h: torch.Tensor,
    T_gas: torch.Tensor,
    k0: ScalarOrTensor,
    k1: ScalarOrTensor,
    scaling: Mapping[str, float],
    k0_ref: float = 11.4,
    create_graph: bool = True,
) -> torch.Tensor:
    """Tensor-compatible nondimensional Robin convection boundary residual.

    r_bc = ((K0 + K1 * T_ref * T*) / K0_ref) * (grad* T* . n)
           + (h * L_ref / K0_ref) * (T* - T*_gas)

    Uses outward unit normals `n`, per-point `h` [W/(m^2 K)] and `T_gas` [K],
    and fixed `k0_ref` so O(1) residual scaling stays invariant when K0, K1
    are trainable.
    """
    _validate_inputs(inputs)
    _validate_normals(normals, inputs)
    _validate_column_tensor(h, inputs, "h", allow_negative=False)
    _validate_column_tensor(T_gas, inputs, "T_gas", allow_negative=True)
    _validate_scaling_v03(scaling)
    _validate_positive_python_real("k0_ref", k0_ref)

    normalized_inputs = normalize_inputs_v03(inputs, scaling)
    coordinates = normalized_inputs.detach().clone().requires_grad_(True)
    T_nd = model(coordinates)

    if T_nd.shape != (coordinates.shape[0], 1):
        raise ValueError("model output must have shape (batch_size, 1).")

    if T_nd.requires_grad:
        grad = torch.autograd.grad(
            outputs=T_nd,
            inputs=coordinates,
            grad_outputs=torch.ones_like(T_nd),
            create_graph=create_graph,
            allow_unused=True,
        )[0]
        if grad is None:
            grad_xyz = coordinates.new_zeros((coordinates.shape[0], 3))
        else:
            grad_xyz = grad[:, 0:3]
    else:
        grad_xyz = coordinates.new_zeros((coordinates.shape[0], 3))

    dT_dn_nd = torch.sum(grad_xyz * normals, dim=1, keepdim=True)

    L_ref = float(scaling["L_ref_m"])
    T_ref = float(scaling["T_ref_K"])
    T_offset = float(scaling["T_offset_K"])
    k0_ref_f = float(k0_ref)

    k0_t = _as_scalar_tensor("k0", k0, normalized_inputs)
    k1_t = _as_scalar_tensor("k1", k1, normalized_inputs, allow_zero=True)

    k_scaled = (k0_t + k1_t * (T_ref * T_nd)) / k0_ref_f
    bi_ref = (h * L_ref) / k0_ref_f
    T_gas_nd = (T_gas - T_offset) / T_ref

    return k_scaled * dT_dn_nd + bi_ref * (T_nd - T_gas_nd)


def compute_data_loss_v03(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    scaling: Mapping[str, float],
) -> torch.Tensor:
    normalized_inputs = normalize_inputs_v03(inputs, scaling)
    _validate_column_tensor(targets, inputs, "targets")
    normalized_targets = normalize_temperature_v03(targets, scaling)
    predictions = model(normalized_inputs)
    if predictions.shape != normalized_targets.shape:
        raise ValueError("model output must match target shape.")
    return F.mse_loss(predictions, normalized_targets)


def compute_initial_loss_v03(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    scaling: Mapping[str, float],
) -> torch.Tensor:
    normalized_inputs = normalize_inputs_v03(inputs, scaling)
    _validate_column_tensor(targets, inputs, "targets")
    normalized_targets = normalize_temperature_v03(targets, scaling)
    predictions = model(normalized_inputs)
    if predictions.shape != normalized_targets.shape:
        raise ValueError("model output must match target shape.")
    return F.mse_loss(predictions, normalized_targets)


def compute_pde_loss_v03(
    model: nn.Module,
    inputs: torch.Tensor,
    k0: ScalarOrTensor,
    k1: ScalarOrTensor,
    cp0: ScalarOrTensor,
    cp1: ScalarOrTensor,
    rho: ScalarOrTensor,
    scaling: Mapping[str, float],
) -> torch.Tensor:
    residual = compute_pde_residual_v03(
        model=model,
        inputs=inputs,
        k0=k0,
        k1=k1,
        cp0=cp0,
        cp1=cp1,
        rho=rho,
        scaling=scaling,
        create_graph=True,
    )
    return torch.mean(residual ** 2)


def compute_boundary_loss_v03(
    model: nn.Module,
    inputs: torch.Tensor,
    normals: torch.Tensor,
    h: torch.Tensor,
    T_gas: torch.Tensor,
    k0: ScalarOrTensor,
    k1: ScalarOrTensor,
    scaling: Mapping[str, float],
    k0_ref: float = 11.4,
) -> torch.Tensor:
    residual = compute_robin_residual_v03(
        model=model,
        inputs=inputs,
        normals=normals,
        h=h,
        T_gas=T_gas,
        k0=k0,
        k1=k1,
        scaling=scaling,
        k0_ref=k0_ref,
        create_graph=True,
    )
    return torch.mean(residual ** 2)


def _validate_group_v03(
    datasets: Mapping[str, Mapping[str, object]],
    group_key: str,
    requires_targets: bool,
    extra_keys: Tuple[str, ...],
) -> Mapping[str, object]:
    if not isinstance(datasets, Mapping):
        raise TypeError("datasets must be a mapping.")
    if group_key not in datasets:
        raise ValueError(f"Missing dataset group: {group_key}")

    group = datasets[group_key]
    if not isinstance(group, Mapping):
        raise TypeError(f"{group_key} dataset must be a mapping.")
    if "inputs" not in group:
        raise ValueError(f"Missing inputs in {group_key} dataset.")

    inputs = group["inputs"]
    _validate_inputs(inputs, f"{group_key}.inputs")

    if requires_targets:
        if "targets" not in group or group["targets"] is None:
            raise ValueError(f"Missing targets in {group_key} dataset.")
        _validate_column_tensor(group["targets"], inputs, f"{group_key}.targets")

    for key in extra_keys:
        if key not in group or group[key] is None:
            raise ValueError(f"Missing '{key}' in {group_key} dataset.")

    return group


def compute_composite_loss_v03(
    model: nn.Module,
    datasets: Mapping[str, Mapping[str, object]],
    k0: ScalarOrTensor,
    k1: ScalarOrTensor,
    cp0: ScalarOrTensor,
    cp1: ScalarOrTensor,
    rho: ScalarOrTensor,
    scaling: Mapping[str, float],
    k0_ref: float = 11.4,
    weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, torch.Tensor]:
    """Compute the four-component v0.3 composite PINN loss."""
    active_weights = dict(DEFAULT_WEIGHTS_V03) if weights is None else dict(weights)
    _validate_weights_v03(active_weights)
    _validate_scaling_v03(scaling)

    validated = {
        loss_name: _validate_group_v03(datasets, group_key, req_targets, extra_keys)
        for loss_name, (group_key, req_targets, extra_keys) in LOSS_GROUPS_V03.items()
    }

    data_loss = compute_data_loss_v03(
        model,
        validated["data"]["inputs"],
        validated["data"]["targets"],
        scaling,
    )
    pde_loss = compute_pde_loss_v03(
        model,
        validated["pde"]["inputs"],
        k0=k0,
        k1=k1,
        cp0=cp0,
        cp1=cp1,
        rho=rho,
        scaling=scaling,
    )
    boundary_loss = compute_boundary_loss_v03(
        model,
        validated["boundary"]["inputs"],
        validated["boundary"]["normals"],
        validated["boundary"]["h"],
        validated["boundary"]["T_gas"],
        k0=k0,
        k1=k1,
        scaling=scaling,
        k0_ref=k0_ref,
    )
    initial_loss = compute_initial_loss_v03(
        model,
        validated["initial"]["inputs"],
        validated["initial"]["targets"],
        scaling,
    )

    total_loss = (
        active_weights["data"] * data_loss
        + active_weights["pde"] * pde_loss
        + active_weights["boundary"] * boundary_loss
        + active_weights["initial"] * initial_loss
    )

    return {
        "total": total_loss,
        "data": data_loss,
        "pde": pde_loss,
        "boundary": boundary_loss,
        "initial": initial_loss,
    }
