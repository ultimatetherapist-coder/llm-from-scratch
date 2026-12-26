import torch
import torch.nn.functional as F

torch.manual_seed(42)

X = torch.tensor([
    [0.8, 0.5, 0.9],
    [0.2, 0.7, 0.4],
    [0.6, 0.1, 0.8]
])

w1 = torch.randn(3, 4)
b1 = torch.zeros(4)

w2 = torch.randn(4, 2)
b2 = torch.zeros(2)

z1 = torch.matmul(X,w1) + b1

h1 = F.gelu(z1)

z2 = torch.matmul(h1,w2) + b2

print("Z1:", z1)
print("H1:", h1)
print("Z2:", z2)

print("Z1 shape:", z1.shape)
print("H1 shape:", h1.shape)
print("Z2 shape:", z2.shape)

total_params = w1.numel() + b1.numel() + w2.numel() + b2.numel()

print("Total parameters:", total_params)