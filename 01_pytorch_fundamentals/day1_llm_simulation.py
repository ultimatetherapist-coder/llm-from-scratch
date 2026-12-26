import torch

embeddings = torch.tensor([
    [0.1, 0.2, 0.3, 0.4],
    [0.5, 0.6, 0.7, 0.8],
    [0.2, 0.4, 0.6, 0.8],
    [0.1, 0.3, 0.5, 0.7]
])

weights = torch.tensor([
    [0.1, 0.2],
    [0.3, 0.4],
    [0.5, 0.6],
    [0.7, 0.8]
])

bias = torch.tensor([0.1, 0.2])
print(embeddings.shape)
print(embeddings[2])
X = embeddings @ weights

Y = X + bias
print(Y.unsqueeze(0))
print(Y.squeeze())
Z = torch.dot(embeddings[0],embeddings[1])
print(Y.shape)
