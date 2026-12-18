
import torch


def compute_first_derivatives(model, inputs, create_graph=True):
    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError("inputs must have shape (batch_size, 4)")

    if not inputs.is_floating_point():
        raise TypeError("inputs must have a floating-point dtype")

    coordinates = inputs.detach().clone().requires_grad_(True)

    temperature = model(coordinates)

    if temperature.shape != (coordinates.shape[0], 1):
        raise ValueError("model output must have shape (batch_size, 1)")

    gradients = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=create_graph,
    )[0]

    return {
        "T_x": gradients[:, 0:1],
        "T_y": gradients[:, 1:2],
        "T_z": gradients[:, 2:3],
        "T_t": gradients[:, 3:4],
    }


def compute_second_derivatives(model, inputs, create_graph=True):
    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError("inputs must have shape (batch_size, 4)")

    if not inputs.is_floating_point():
        raise TypeError("inputs must have a floating-point dtype")

    coordinates = inputs.detach().clone().requires_grad_(True)

    temperature = model(coordinates)

    if temperature.shape != (coordinates.shape[0], 1):
        raise ValueError("model output must have shape (batch_size, 1)")

    first_gradients = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]

    second_derivatives = {}

    for index, name in enumerate(("T_xx", "T_yy", "T_zz")):
        first_derivative = first_gradients[:, index:index + 1]

        if not first_derivative.requires_grad:
            second_derivatives[name] = torch.zeros_like(first_derivative)
            continue

        second_gradient = torch.autograd.grad(
            outputs=first_derivative,
            inputs=coordinates,
            grad_outputs=torch.ones_like(first_derivative),
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=True,
        )[0]

        if second_gradient is None:
            second_derivatives[name] = torch.zeros_like(first_derivative)
        else:
            second_derivatives[name] = second_gradient[:, index:index + 1]

    return second_derivatives


def compute_pde_residual(model, inputs, alpha, create_graph=True):
    import math
    import numbers

    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        raise TypeError("alpha must be a real number")

    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")

    first_derivatives = compute_first_derivatives(
        model,
        inputs,
        create_graph=create_graph,
    )

    second_derivatives = compute_second_derivatives(
        model,
        inputs,
        create_graph=create_graph,
    )

    return (
        first_derivatives["T_t"]
        - alpha * (
            second_derivatives["T_xx"]
            + second_derivatives["T_yy"]
            + second_derivatives["T_zz"]
        )
    )
