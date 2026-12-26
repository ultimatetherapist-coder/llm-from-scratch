import torch
import math

z = torch.tensor([-5.0, -2.0, 0.0, 2.0, 5.0])

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

results = []

for i in range(len(z)):
    output = sigmoid(z[i])
    results.append(output)

print(results)
print(torch.sigmoid(z))