
import torch
import torch.nn as nn


class PINN(nn.Module):

    def __init__(self):
        super(PINN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),

            nn.Linear(16, 16),
            nn.Tanh(),

            nn.Linear(16, 1)
        )

        # Xavier weight initialization
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        temperature = self.network(inputs)
        return temperature


if __name__ == "__main__":

    model = PINN()

    inputs = torch.tensor([
        [1.0, 2.0, 3.0, 0.0],
        [2.0, 3.0, 4.0, 1.0],
        [3.0, 4.0, 5.0, 2.0]
    ])

    predictions = model(inputs)

    print("Input:")
    print(inputs)

    print("Input shape:", inputs.shape)

    print("\nPredicted temperature:")
    print(predictions)

    print("Output shape:", predictions.shape)
