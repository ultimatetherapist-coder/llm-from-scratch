import torch

z = torch.tensor([-2.5, 1.3, -0.8, 0.0, 4.2])

def relu(x):
    if x < 0:
        return 0
    else:
        return x
results = []
for i in range(len(z)):
    output = relu(z[i])
    results.append(output)

print(results)
print("Pytorch inbuild fn:", torch.relu(z))