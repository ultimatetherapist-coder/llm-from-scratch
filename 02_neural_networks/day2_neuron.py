import torch

inputs = torch.tensor([0.8, 0.5, 0.9])
weights = torch.tensor([0.6, 0.2, 0.7])
bias = torch.tensor(0.1)

output = torch.dot(inputs,weights) + bias
print(output)