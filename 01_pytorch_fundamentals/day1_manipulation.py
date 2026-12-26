import torch

A = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

B = torch.tensor([10, 20, 30])

C = torch.tensor([1, 2, 3, 4, 5, 6])
print(A.T)
D = C.reshape(3,2)
print(D)
print(C.reshape(2,-1))
E = B.unsqueeze(0)
print(E)
print(B.unsqueeze(1))
print(E.squeeze)
print(A + B)