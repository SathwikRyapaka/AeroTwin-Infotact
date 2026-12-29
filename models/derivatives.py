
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


def compute_v03_pde_residual(
    model,
    inputs,
    k0: float = 11.4,
    k1: float = 0.016,
    cp0: float = 435.0,
    cp1: float = 0.20,
    rho: float = 8190.0,
    create_graph: bool = True,
):
    """Dataset v0.3 nonlinear transient heat residual with k(T) and cp(T):
    r_pde = rho * cp(T) * T_t - [k(T) * (T_xx + T_yy + T_zz) + K1 * |grad T|^2].
    """
    coordinates = inputs.detach().clone().requires_grad_(True)
    temperature = model(coordinates)
    if temperature.shape != (coordinates.shape[0], 1):
        raise ValueError("model output must have shape (batch_size, 1)")

    first = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]
    t_x, t_y, t_z, t_t = first[:, 0:1], first[:, 1:2], first[:, 2:3], first[:, 3:4]

    t_xx = torch.autograd.grad(
        t_x, coordinates, torch.ones_like(t_x), create_graph=create_graph, retain_graph=True, allow_unused=True
    )[0]
    t_yy = torch.autograd.grad(
        t_y, coordinates, torch.ones_like(t_y), create_graph=create_graph, retain_graph=True, allow_unused=True
    )[0]
    t_zz = torch.autograd.grad(
        t_z, coordinates, torch.ones_like(t_z), create_graph=create_graph, retain_graph=True, allow_unused=True
    )[0]

    laplacian = (
        (torch.zeros_like(t_x) if t_xx is None else t_xx[:, 0:1])
        + (torch.zeros_like(t_y) if t_yy is None else t_yy[:, 1:2])
        + (torch.zeros_like(t_z) if t_zz is None else t_zz[:, 2:3])
    )
    grad_sq = t_x**2 + t_y**2 + t_z**2

    k_t = k0 + k1 * (temperature - 300.0)
    cp_t = cp0 + cp1 * (temperature - 300.0)
    return rho * cp_t * t_t - (k_t * laplacian + k1 * grad_sq)


def compute_v03_bc_residual(
    model,
    inputs,
    normals,
    h_conv,
    t_gas,
    k0: float = 11.4,
    k1: float = 0.016,
    create_graph: bool = True,
):
    """Dataset v0.3 Robin convection boundary residual:
    r_bc = k(T) * (grad T . n) + h * (T - T_gas).
    """
    coordinates = inputs.detach().clone().requires_grad_(True)
    temperature = model(coordinates)
    first = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=create_graph,
    )[0]
    dT_dn = (
        first[:, 0:1] * normals[:, 0:1]
        + first[:, 1:2] * normals[:, 1:2]
        + first[:, 2:3] * normals[:, 2:3]
    )
    k_t = k0 + k1 * (temperature - 300.0)
    return k_t * dT_dn + h_conv * (temperature - t_gas)
