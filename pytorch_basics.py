
import torch

# Check PyTorch installation
print("PyTorch version:", torch.__version__)

# Create sample coordinate data
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])
z = torch.tensor([3.0, 4.0, 5.0])
t = torch.tensor([0.0, 1.0, 2.0])

# Combine coordinates and time
inputs = torch.stack((x, y, z, t), dim=1)

print("Model inputs:")
print(inputs)

print("Input shape:", inputs.shape)
