import torch

def train(learning_rate, epochs):

    w = torch.tensor(8., requires_grad=True)

    for epoch in range(epochs):

        loss = (w-3)**2

        loss.backward()

        with torch.no_grad():
            w -= learning_rate*w.grad

        w.grad.zero_()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

    print("Final weight:", w.item())
    print("Final loss:", ((w - 3)**2).item())


learning_rates = [0.01, 0.1, 0.5, 0.9, 1.1]

for lr in learning_rates:
    print(f"\nLearning rate: {lr}")
    train(lr, 50)