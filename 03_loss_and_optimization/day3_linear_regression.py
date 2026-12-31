import torch
import torch.nn.functional as F

X = torch.tensor([1., 2., 3., 4., 5.])
actual = torch.tensor([5., 8., 11., 14., 17.])

# w = torch.tensor(0., requires_grad=True)
# b = torch.tensor(0., requires_grad=True)

# predicted = X*w + b

# loss = F.mse_loss(predicted ,actual)

# loss.backward()

# print("Predictions:", predicted)
# print("Loss:", loss)
# print("Weight gradient:", w.grad)
# print("Bias gradient:", b.grad)

# Fresh initialization

w = torch.tensor(0., requires_grad=True)
b = torch.tensor(0., requires_grad=True)

learning_rate = 0.01
epochs = 2000

for epoch in range(epochs):

    predicted = X*w + b

    loss = F.mse_loss(predicted , actual)

    loss.backward()

    with torch.no_grad():
        w -= learning_rate*w.grad
        b -= learning_rate*b.grad

    w.grad.zero_()
    b.grad.zero_()

    if epoch % 200 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

print("Final weight:", w.item())
print("Final bias:", b.item())
print("Final predictions:", X*w + b)

# inference

X_test = torch.tensor([6., 7., 10., 20.])

with torch.no_grad():
    test_predictions = X_test*w + b

print("Test predictions:", test_predictions)