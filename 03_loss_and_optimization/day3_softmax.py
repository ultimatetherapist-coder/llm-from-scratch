import torch
# single dimension softmax
logits_tensor = torch.tensor([2., 1., 0.])

def softmax_torch(logits):
    exponentials = torch.exp(logits)
    deno = torch.sum(exponentials)
    softmax_probab = exponentials/deno
    return softmax_probab

probabilities = softmax_torch(logits_tensor)

print("PyTorch Softmax:", probabilities)
print("Sum of probabilities:", torch.sum(probabilities))
print("Output shape:", probabilities.shape)
# numerical stable softmax
large_logits = torch.tensor([1000., 1001., 1002.])

def stable_softmax(logits):
    z = torch.sub(logits , torch.max(logits))
    expo = torch.exp(z)
    denomi = torch.sum(expo)
    return expo/denomi

probabilities = stable_softmax(large_logits)

print("Stable Softmax:", probabilities)
print("Sum of probabilities:", torch.sum(probabilities))

# multidimensional stable softmax

logits_2d = torch.tensor([
    [1000., 1001., 1002.],
    [2000., 2001., 2002.]
])

def stable_softmax_2d(logits):
    z = torch.sub(logits,torch.max(logits,dim=1,keepdim=True).values)
    expo = torch.exp(z)
    deno = torch.sum(expo,dim=1,keepdim=True)
    softmax_multidim = expo/deno
    return softmax_multidim

probabilities = stable_softmax_2d(logits_2d)

print("Multidimensional Softmax:", probabilities)
print("Row sums:", torch.sum(probabilities, dim=1))
print("Output shape:", probabilities.shape)