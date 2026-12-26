import torch
scalar = torch.tensor(5)
vector = torch.tensor([1,2,3])
matrix = torch.tensor([[1,2],[3,4]])
print("Scalar:", scalar.ndim)
print("Vector:", vector.ndim)
print("Matrix:", matrix.ndim)

print("Scalar:", scalar.shape)
print("Vector:", vector.shape)
print("Matrix:", matrix.shape)

print("Scalar:", scalar.dtype)
print("Vector:", vector.dtype)
print("Matrix:", matrix.dtype)

print("Scalar:", scalar.numel())
print("Vector:", vector.numel())
print("Matrix:", matrix.numel())

