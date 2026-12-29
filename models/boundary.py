import math
import numbers

import torch

from models.derivatives import compute_first_derivatives


def compute_boundary_residual(
    model,
    inputs,
    normals,
    k,
    h,
    T_inf,
    create_graph=True,
):
    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError("inputs must have shape (batch_size, 4)")

    if not inputs.is_floating_point():
        raise TypeError("inputs must have a floating-point dtype")

    if not isinstance(normals, torch.Tensor):
        raise TypeError("normals must be a torch.Tensor")

    if normals.shape != (inputs.shape[0], 3):
        raise ValueError("normals must have shape (batch_size, 3)")

    if not normals.is_floating_point():
        raise TypeError("normals must have a floating-point dtype")

    if normals.dtype != inputs.dtype:
        raise TypeError("normals and inputs must have the same dtype")

    if normals.device != inputs.device:
        raise ValueError("normals and inputs must be on the same device")

    if not torch.isfinite(normals).all():
        raise ValueError("normals must contain finite values")

    normal_magnitudes = torch.linalg.vector_norm(
        normals,
        ord=2,
        dim=1,
    )

    if not torch.allclose(
        normal_magnitudes,
        torch.ones_like(normal_magnitudes),
        rtol=1e-4,
        atol=1e-4,
    ):
        raise ValueError("normals must be unit vectors")

    parameters = {
        "k": k,
        "h": h,
        "T_inf": T_inf,
    }

    for name, value in parameters.items():
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"{name} must be a real number")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

    if k <= 0:
        raise ValueError("k must be positive")

    if h < 0:
        raise ValueError("h must be non-negative")

    derivatives = compute_first_derivatives(
        model,
        inputs,
        create_graph=create_graph,
    )

    temperature = model(inputs)

    gradient = torch.cat(
        [
            derivatives["T_x"],
            derivatives["T_y"],
            derivatives["T_z"],
        ],
        dim=1,
    )

    normal_derivative = torch.sum(
        gradient * normals,
        dim=1,
        keepdim=True,
    )

    residual = (
        -k * normal_derivative
        - h * (temperature - T_inf)
    )

    return residual
