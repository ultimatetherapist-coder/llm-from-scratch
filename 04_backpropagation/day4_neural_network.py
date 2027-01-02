import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

X = torch.tensor([
    [0.2, 0.1],
    [0.3, 0.2],
    [0.4, 0.3],
    [0.7, 0.8],
    [0.8, 0.7],
    [0.9, 0.9]
])

targets = torch.tensor([0, 0, 0, 1, 1, 1])


class MotorClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(2, 8)
        self.layer2 = nn.Linear(8, 8)
        self.layer3 = nn.Linear(8, 2)
        self.activation = nn.GELU()

    def forward(self, x):

        x = self.activation(self.layer1(x))
        x = self.activation(self.layer2(x))
        x = self.layer3(x)

        return x


model = MotorClassifier()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.01,
    weight_decay=0.01
)

epochs = 500

model.train()

for epoch in range(epochs):

    optimizer.zero_grad()

    logits = model(X)

    loss = F.cross_entropy(logits, targets)

    loss.backward()

    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.6f}")


model.eval()

with torch.no_grad():

    logits = model(X)

    probabilities = torch.softmax(logits, dim=-1)

    predictions = torch.argmax(logits, dim=-1)

    accuracy = (predictions == targets).float().mean() * 100

print("Probabilities:", probabilities)
print("Predictions:", predictions)
print("Accuracy:", accuracy.item(), "%")

print("Total parameters:",
      sum(p.numel() for p in model.parameters()))