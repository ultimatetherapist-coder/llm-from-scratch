import torch
import torch.nn.functional as F

logits = torch.tensor([
    [
        [0.5, 3.2, 0.1, 0.4, 0.2],
        [0.1, 0.5, 4.0, 0.2, 0.3],
        [0.2, 0.1, 0.4, 3.5, 0.5]
    ],
    [
        [0.3, 2.8, 0.4, 0.1, 0.2],
        [0.2, 0.4, 0.3, 0.5, 3.1],
        [2.5, 0.3, 0.1, 0.2, 0.4]
    ]
])

targets = torch.tensor([
    [1, 2, 3],
    [1, 4, 0]
])

B, T, V = logits.shape

logits_flat = torch.reshape(logits,(B*T,V))

targets_flat = targets.reshape(B*T)

loss = F.cross_entropy(logits_flat,targets_flat)

token_losses = F.cross_entropy(
    logits_flat, targets_flat, reduction="none"
)

token_losses = token_losses.reshape(B, T)

print("Cross-Entropy Loss:", loss)
print("Individual token losses:", token_losses)
print("Mean token loss:", torch.mean(token_losses))