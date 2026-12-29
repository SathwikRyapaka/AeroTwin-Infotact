import math
import numbers

import torch
import torch.nn.functional as F

from models.derivatives import (
    compute_first_derivatives,
    compute_second_derivatives,
)


NORMALIZATION_KEYS = (
    "x_scale",
    "y_scale",
    "z_scale",
    "t_scale",
    "T_offset",
    "T_scale",
)

LOSS_GROUPS = {
    "data": ("sensors", True),
    "pde": ("collocation", False),
    "boundary": ("boundary", True),
    "initial": ("initial", True),
}

DEFAULT_WEIGHTS = {
    "data": 10.0,
    "pde": 1.0,
    "boundary": 10.0,
    "initial": 10.0,
}


def _validate_normalization(normalization):
    if not isinstance(normalization, dict):
        raise TypeError("normalization must be a dictionary")

    missing = [
        key for key in NORMALIZATION_KEYS
        if key not in normalization
    ]

    if missing:
        raise ValueError(
            f"Missing normalization values: {missing}"
        )

    for key in NORMALIZATION_KEYS:
        value = normalization[key]

        if isinstance(value, bool) or not isinstance(
            value, numbers.Real
        ):
            raise TypeError(
                f"{key} must be a real number"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"{key} must be finite"
            )

        if key != "T_offset" and value <= 0:
            raise ValueError(
                f"{key} must be positive"
            )


def _validate_inputs(inputs):
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor")

    if inputs.ndim != 2 or inputs.shape[1] != 4:
        raise ValueError(
            "inputs must have shape (batch_size, 4)"
        )

    if inputs.shape[0] == 0:
        raise ValueError("inputs cannot be empty")

    if not inputs.is_floating_point():
        raise TypeError(
            "inputs must have a floating-point dtype"
        )

    if not torch.isfinite(inputs).all():
        raise ValueError("inputs must contain finite values")


def _validate_targets(targets, inputs):
    if not isinstance(targets, torch.Tensor):
        raise TypeError("targets must be a torch.Tensor")

    if targets.shape != (inputs.shape[0], 1):
        raise ValueError(
            "targets must have shape (batch_size, 1)"
        )

    if not targets.is_floating_point():
        raise TypeError(
            "targets must have a floating-point dtype"
        )

    if targets.device != inputs.device:
        raise ValueError(
            "inputs and targets must be on the same device"
        )

    if not torch.isfinite(targets).all():
        raise ValueError("targets must contain finite values")


def _validate_positive_coefficient(name, value):
    if isinstance(value, bool) or not isinstance(
        value, numbers.Real
    ):
        raise TypeError(
            f"{name} must be a real number"
        )

    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and positive"
        )


def _validate_weights(weights):
    if not isinstance(weights, dict):
        raise TypeError("weights must be a dictionary")

    missing = set(DEFAULT_WEIGHTS) - set(weights)
    extra = set(weights) - set(DEFAULT_WEIGHTS)

    if missing:
        raise ValueError(
            f"Missing loss weights: {sorted(missing)}"
        )

    if extra:
        raise ValueError(
            f"Unexpected loss weights: {sorted(extra)}"
        )

    for name, value in weights.items():
        if isinstance(value, bool) or not isinstance(
            value, numbers.Real
        ):
            raise TypeError(
                f"{name} weight must be a real number"
            )

        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"{name} weight must be finite and non-negative"
            )


def _validate_dataset_group(datasets, group, requires_targets):
    if not isinstance(datasets, dict):
        raise TypeError("datasets must be a dictionary")

    if group not in datasets:
        raise ValueError(
            f"Missing dataset group: {group}"
        )

    dataset = datasets[group]

    if not isinstance(dataset, dict):
        raise TypeError(
            f"{group} dataset must be a dictionary"
        )

    if "inputs" not in dataset:
        raise ValueError(
            f"Missing inputs in {group} dataset"
        )

    inputs = dataset["inputs"]
    _validate_inputs(inputs)

    if requires_targets:
        if "targets" not in dataset:
            raise ValueError(
                f"Missing targets in {group} dataset"
            )

        _validate_targets(dataset["targets"], inputs)

    return dataset


def normalize_inputs(inputs, normalization):
    _validate_inputs(inputs)
    _validate_normalization(normalization)

    scales = inputs.new_tensor([
        normalization["x_scale"],
        normalization["y_scale"],
        normalization["z_scale"],
        normalization["t_scale"],
    ])

    return inputs / scales


def normalize_temperature(targets, normalization):
    _validate_normalization(normalization)

    if not isinstance(targets, torch.Tensor):
        raise TypeError("targets must be a torch.Tensor")

    if not targets.is_floating_point():
        raise TypeError(
            "targets must have a floating-point dtype"
        )

    if not torch.isfinite(targets).all():
        raise ValueError("targets must contain finite values")

    return (
        targets - normalization["T_offset"]
    ) / normalization["T_scale"]


def compute_data_loss(model, inputs, targets, normalization):
    normalized_inputs = normalize_inputs(inputs, normalization)
    normalized_targets = normalize_temperature(
        targets, normalization
    )

    _validate_targets(targets, inputs)

    predictions = model(normalized_inputs)

    if predictions.shape != normalized_targets.shape:
        raise ValueError(
            "model output must match target shape"
        )

    return F.mse_loss(predictions, normalized_targets)


def compute_pde_loss(
    model,
    inputs,
    alpha_x,
    alpha_y,
    alpha_z,
    normalization,
):
    _validate_inputs(inputs)
    _validate_normalization(normalization)

    _validate_positive_coefficient("alpha_x", alpha_x)
    _validate_positive_coefficient("alpha_y", alpha_y)
    _validate_positive_coefficient("alpha_z", alpha_z)

    normalized_inputs = normalize_inputs(
        inputs, normalization
    )

    first = compute_first_derivatives(
        model,
        normalized_inputs,
        create_graph=True,
    )

    second = compute_second_derivatives(
        model,
        normalized_inputs,
        create_graph=True,
    )

    residual = (
        first["T_t"]
        - alpha_x * second["T_xx"]
        - alpha_y * second["T_yy"]
        - alpha_z * second["T_zz"]
    )

    return torch.mean(residual ** 2)


def compute_boundary_loss(
    model, inputs, targets, normalization
):
    normalized_inputs = normalize_inputs(
        inputs, normalization
    )
    normalized_targets = normalize_temperature(
        targets, normalization
    )

    _validate_targets(targets, inputs)

    predictions = model(normalized_inputs)

    if predictions.shape != normalized_targets.shape:
        raise ValueError(
            "model output must match target shape"
        )

    return F.mse_loss(predictions, normalized_targets)


def compute_initial_loss(
    model, inputs, targets, normalization
):
    normalized_inputs = normalize_inputs(
        inputs, normalization
    )
    normalized_targets = normalize_temperature(
        targets, normalization
    )

    _validate_targets(targets, inputs)

    predictions = model(normalized_inputs)

    if predictions.shape != normalized_targets.shape:
        raise ValueError(
            "model output must match target shape"
        )

    return F.mse_loss(predictions, normalized_targets)


def compute_composite_loss(
    model,
    datasets,
    alpha_x,
    alpha_y,
    alpha_z,
    normalization,
    weights=None,
):
    if weights is None:
        weights = DEFAULT_WEIGHTS.copy()

    _validate_weights(weights)
    _validate_normalization(normalization)

    validated = {
        name: _validate_dataset_group(
            datasets, group, requires_targets
        )
        for name, (group, requires_targets)
        in LOSS_GROUPS.items()
    }

    data_loss = compute_data_loss(
        model,
        validated["data"]["inputs"],
        validated["data"]["targets"],
        normalization,
    )

    pde_loss = compute_pde_loss(
        model,
        validated["pde"]["inputs"],
        alpha_x,
        alpha_y,
        alpha_z,
        normalization,
    )

    boundary_loss = compute_boundary_loss(
        model,
        validated["boundary"]["inputs"],
        validated["boundary"]["targets"],
        normalization,
    )

    initial_loss = compute_initial_loss(
        model,
        validated["initial"]["inputs"],
        validated["initial"]["targets"],
        normalization,
    )

    total_loss = (
        weights["data"] * data_loss
        + weights["pde"] * pde_loss
        + weights["boundary"] * boundary_loss
        + weights["initial"] * initial_loss
    )

    return {
        "total": total_loss,
        "data": data_loss,
        "pde": pde_loss,
        "boundary": boundary_loss,
        "initial": initial_loss,
    }
