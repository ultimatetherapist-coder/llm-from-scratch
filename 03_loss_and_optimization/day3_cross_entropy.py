import torch

actual = torch.tensor([1., 0., 0., 0., 0.])
predicted = torch.tensor([0.7, 0.15, 0.08, 0.05, 0.02])

def cross_entropy_torch(actual, predicted):
    cross_entropy = -torch.mul(actual,torch.log(predicted))
    loss = torch.sum(cross_entropy)
    return loss

loss = cross_entropy_torch(actual, predicted)
print("Cross-Entropy Loss:", loss)

# Cross-Entropy using class indices

predicted = torch.tensor([0.7, 0.15, 0.08, 0.05, 0.02])
target = 2

def cross_entropy_index(predicted, target):
    cross_entropy = -torch.log(predicted[target])
    return cross_entropy

loss = cross_entropy_index(predicted, target)

print("Class Index Cross-Entropy:", loss)

# Batched Cross-Entropy

predicted_batch = torch.tensor([
    [0.70, 0.15, 0.08, 0.05, 0.02],
    [0.10, 0.20, 0.50, 0.15, 0.05],
    [0.05, 0.10, 0.15, 0.10, 0.60]
])

targets = torch.tensor([0, 2, 4])

def cross_entropy_batch(predicted, targets):
    targets = targets.unsqueeze(1)

    correct_probab = torch.gather(predicted,dim = 1 , index = targets)

    loss = -torch.log(correct_probab)
    return torch.mean(loss)

loss = cross_entropy_batch(predicted_batch, targets)

print("Batched Cross-Entropy:", loss)

# Numerically stable Log-Softmax
# instead of softmax and then log we directly combine them s prevent numerical underflow

logits = torch.tensor([2., 1., 0.])

def stable_log_softmax(logits):
    z = torch.sub(logits,torch.max(logits))
    expo = torch.exp(z)
    sum = torch.sum(expo)
    log = torch.log(sum)
    return torch.sub(z,log)

log_probabilities = stable_log_softmax(logits)

print("Log-Softmax:", log_probabilities)
print("Output shape:", log_probabilities.shape)

# verifying numerical stability

large_logits = torch.tensor([1000., 0., -1000.])

print("Standard approach:")
print(torch.log(torch.softmax(large_logits, dim=-1)))

print("Numerically stable approach:")
print(stable_log_softmax(large_logits))

# multidimensional log-softmax 

logits_batch = torch.tensor([
    [2., 1., 0.],
    [1000., 1001., 1002.]
])

def stable_log_softmax_batch(logits):
    z = torch.sub(logits,torch.max(logits,dim=-1,keepdim = True).values)
    expo = torch.exp(z)
    sum = torch.sum(expo,dim=-1,keepdim = True)
    log = torch.log(sum)
    return torch.sub(z,log)

print("Multidimensional log softmax")
print(stable_log_softmax_batch(logits_batch))

# Numerically stable Cross-Entropy from raw logits

logits_batch = torch.tensor([
    [2., 1., 0.],
    [1000., 1001., 1002.]
])

targets = torch.tensor([0, 2])

def stable_cross_entropy(logits, targets):
    log_probabilities = stable_log_softmax_batch(logits)

    targets = targets.unsqueeze(-1)

    correct_log_probab = torch.gather(
        log_probabilities, dim=-1, index=targets
    )

    loss = -correct_log_probab

    return torch.mean(loss)

loss = stable_cross_entropy(logits_batch, targets)

print("Stable Cross-Entropy:", loss)
print("Loss shape:", loss.shape)

# pytorch built in func log_softmax

import torch.nn.functional as F

log_probabilities = F.log_softmax(logits_batch, dim=-1)

print(log_probabilities)

# pytorch built in func negate log and calculate loss
targets = torch.tensor([0, 2])

loss = F.nll_loss(log_probabilities, targets)

print("NLL Loss:", loss)

# pytorch built in func for cross entropy
loss = F.cross_entropy(logits_batch, targets)

print("Functional Cross-Entropy:", loss)