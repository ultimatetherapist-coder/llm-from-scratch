import torch

matrix = torch.tensor([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print(matrix[1])
print(matrix[:,2])
print(matrix[1,1])
print(matrix[1:])
print(matrix[:,0:2])
print(matrix[1:,1:])