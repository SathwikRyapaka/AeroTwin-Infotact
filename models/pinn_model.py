"""Baseline PINN MLP architecture with Xavier initialization and smooth activations."""

import torch
import torch.nn as nn


class SinActivation(nn.Module):
    """Smooth sinusoidal activation suited for higher-order PDE autograd derivatives."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def _build_activation(name: str) -> nn.Module:
    key = name.strip().lower()
    if key == "tanh":
        return nn.Tanh()
    if key in ("sin", "sinusoidal"):
        return SinActivation()
    raise ValueError(f"Unsupported activation '{name}'. Choose 'tanh' or 'sin'.")


class PINN(nn.Module):
    """Physics-Informed Neural Network mapping (x, y, z, t) -> scalar temperature T."""

    def __init__(
        self,
        in_features: int = 4,
        hidden_dim: int = 16,
        num_hidden_layers: int = 2,
        out_features: int = 1,
        activation: str = "tanh",
    ):
        super().__init__()
        layers = [nn.Linear(in_features, hidden_dim), _build_activation(activation)]
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), _build_activation(activation)])
        layers.append(nn.Linear(hidden_dim, out_features))

        self.network = nn.Sequential(*layers)

        # Xavier/Glorot weight initialization for stable smooth gradients
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


if __name__ == "__main__":
    model = PINN(activation="tanh")
    inputs = torch.tensor(
        [
            [1.0, 2.0, 3.0, 0.0],
            [2.0, 3.0, 4.0, 1.0],
            [3.0, 4.0, 5.0, 2.0],
        ]
    )
    predictions = model(inputs)
    print("Input shape:", inputs.shape)
    print("Output shape:", predictions.shape)
    print("Predicted temperature:\n", predictions)
