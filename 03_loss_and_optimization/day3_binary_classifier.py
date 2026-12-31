import torch
import torch.nn.functional as F

X = torch.tensor([
    [0.2, 0.1],
    [0.3, 0.2],
    [0.4, 0.3],
    [0.7, 0.8],
    [0.8, 0.7],
    [0.9, 0.9]
])

actual = torch.tensor([0., 0., 0., 1., 1., 1.])

# w = torch.zeros(2, requires_grad=True)
# b = torch.tensor(0., requires_grad=True)

# logits = X @ w + b

# probabilities = torch.sigmoid(logits)

# loss = F.binary_cross_entropy_with_logits(logits , actual)

# loss.backward()

# print("Logits:", logits)
# print("Probabilities:", probabilities)
# print("Loss:", loss)
# print("Weight gradients:", w.grad)
# print("Bias gradient:", b.grad)

# training the model

w = torch.zeros(2, requires_grad=True)
b = torch.tensor(0., requires_grad=True)

learning_rate = 0.1
epochs = 2000

for epoch in range(epochs):

    logits = X @ w + b

    loss = F.binary_cross_entropy_with_logits(logits,actual)

    loss.backward()

    with torch.no_grad():
        w -= learning_rate*w.grad
        b -= learning_rate*b.grad

    w.grad.zero_()
    b.grad.zero_()

    if epoch % 200 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

print("Final weights:", w)
print("Final bias:", b)

with torch.no_grad():

    logits = X @ w + b

    probabilities = torch.sigmoid(logits)

    predictions = probabilities >= 0.5

    correct = predictions == actual

    accuracy = torch.mean(correct.float())*100

print("Probabilities:", probabilities)
print("Predicted classes:", predictions)
print("Actual classes:", actual)
print("Accuracy:", accuracy.item(), "%")

X_test = torch.tensor([
    [0.25, 0.15],
    [0.85, 0.80],
    [0.50, 0.50],
    [0.60, 0.30],
    [0.40, 0.80]
])

with torch.no_grad():

    test_logits = X_test @ w + b

    test_probabilities = torch.sigmoid(test_logits)

    test_predictions = test_probabilities >= 0.5

print("Test logits:", test_logits)
print("Test probabilities:", test_probabilities)
print("Test predictions:", test_predictions)