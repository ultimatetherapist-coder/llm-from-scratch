import torch

actual_tensor = torch.tensor([1., 0., 1., 0.])
predicted_tensor = torch.tensor([0.9, 0.2, 0.7, 0.4])

def bce_torch(actual, predicted):
    epsilon = 1e-7
    predicted = torch.clamp(
        predicted,
        min = epsilon,
        max = 1-epsilon
    )
    error = -(torch.mul(actual, torch.log(predicted)) 
              + torch.mul(1-actual, torch.log(1-predicted)))
    return torch.mean(error)

loss = bce_torch(actual_tensor, predicted_tensor)
print("PyTorch BCE Loss:", loss)

import torch.nn.functional as F

loss = F.binary_cross_entropy(predicted_tensor, actual_tensor)
print("Functional BCE Loss:", loss)

import torch.nn as nn

criterion = nn.BCELoss()
loss = criterion(predicted_tensor, actual_tensor)
print("Module BCE Loss:", loss)

actual_edge = torch.tensor([1., 0.])
predicted_edge = torch.tensor([0., 1.])

loss = bce_torch(actual_edge, predicted_edge)
print("Stable BCE Loss:", loss)

logits = torch.tensor([2.0, -1.5, 0.8, -0.4])
actual = torch.tensor([1., 0., 1., 0.])

probabilities = torch.sigmoid(logits)
print("Probabilities:", probabilities)

criterion = nn.BCELoss()
loss = criterion(probabilities, actual)
print("BCELoss:", loss)

criterion = nn.BCEWithLogitsLoss()
loss = criterion(logits, actual)
print("BCEWithLogitsLoss:", loss)