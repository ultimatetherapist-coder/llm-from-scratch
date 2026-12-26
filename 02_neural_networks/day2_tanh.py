import torch
import math

z = torch.tensor([-5.0, -2.0, 0.0, 2.0, 5.0])

def tanh(x):
    tanh = (math.exp(x)-math.exp(-x))/(math.exp(x)+math.exp(-x))
    return tanh

results = []

for i in range(len(z)):
    output = tanh(z[i])
    results.append(output)

print(results)
print(torch.tanh(z))