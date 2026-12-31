import torch

# single iteration

x = torch.tensor(4.)
w = torch.tensor(2., requires_grad=True)
b = torch.tensor(1., requires_grad=True)
actual = torch.tensor(15.)

learning_rate = 0.01

predicted = x*w + b

loss = (predicted - actual)**2

loss.backward()

with torch.no_grad():
    w -= learning_rate*w.grad
    b -= learning_rate*b.grad

new_predicted = x*w + b

new_loss = (new_predicted - actual)**2

print("Original loss:", loss)
print("Updated weight:", w)
print("Updated bias:", b)
print("New prediction:", new_predicted)
print("New loss:", new_loss)

# training the parameters for n number of iterations so that loss is minimum

x = torch.tensor(4.)
w = torch.tensor(2., requires_grad=True)
b = torch.tensor(1., requires_grad=True)
actual = torch.tensor(15.)

learning_rate = 0.01
epochs = 100

for epoch in range(epochs):

    predicted = x*w + b

    loss = (predicted - actual)**2

    loss.backward()

    with torch.no_grad():
        w-= learning_rate*w.grad
        b-= learning_rate*b.grad

    w.grad.zero_()
    b.grad.zero_()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

print("Final weight:", w)
print("Final bias:", b)
print("Final prediction:", x*w + b)