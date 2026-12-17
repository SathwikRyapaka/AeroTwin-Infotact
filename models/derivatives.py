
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
