import torch


class CoordinateNormalizer:

    def __init__(self, method="minmax"):
        if method not in ("minmax", "zscore"):
            raise ValueError(
                "Method must be 'minmax' or 'zscore'."
            )

        self.method = method
        self.offset = None
        self.scale = None

    def fit(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != 4:
            raise ValueError(
                "Expected input shape (N, 4)."
            )

        if inputs.shape[0] == 0:
            raise ValueError("Cannot fit on empty data.")

        if not torch.isfinite(inputs).all():
            raise ValueError("Input contains invalid values.")

        if self.method == "minmax":
            self.offset = inputs.min(dim=0, keepdim=True).values
            maximum = inputs.max(dim=0, keepdim=True).values
            self.scale = maximum - self.offset

        else:
            self.offset = inputs.mean(dim=0, keepdim=True)
            self.scale = inputs.std(
                dim=0, keepdim=True, unbiased=False
            )

        self.scale = torch.where(
            self.scale == 0,
            torch.ones_like(self.scale),
            self.scale
        )

        return self

    def _check_fitted(self):
        if self.offset is None or self.scale is None:
            raise RuntimeError(
                "Call fit() before using the normalizer."
            )

    def transform(self, inputs):
        self._check_fitted()

        offset = self.offset.to(
            device=inputs.device, dtype=inputs.dtype
        )
        scale = self.scale.to(
            device=inputs.device, dtype=inputs.dtype
        )

        return (inputs - offset) / scale

    def inverse_transform(self, normalized_inputs):
        self._check_fitted()

        offset = self.offset.to(
            device=normalized_inputs.device,
            dtype=normalized_inputs.dtype
        )
        scale = self.scale.to(
            device=normalized_inputs.device,
            dtype=normalized_inputs.dtype
        )

        return normalized_inputs * scale + offset

    def first_derivative_factor(
        self, coordinate_index, temperature_scale=1.0
    ):
        self._check_fitted()

        return temperature_scale / self.scale[0, coordinate_index]

    def second_derivative_factor(
        self, coordinate_index, temperature_scale=1.0
    ):
        self._check_fitted()

        scale = self.scale[0, coordinate_index]

        return temperature_scale / (scale ** 2)
