import torch

x = torch.tensor(3.)
w = torch.tensor(2.)
b = torch.tensor(1.)
actual = torch.tensor(10.)

predicted = torch.mul(x,w) + b

loss = (predicted - actual)**2

dw = 2*(predicted-actual)*x

db = 2*(predicted-actual)

print("Predicted output:", predicted)
print("Loss:", loss)
print("Weight gradient:", dw)
print("Bias gradient:", db)

# Automatic differentiation using PyTorch

x = torch.tensor(3.)
w = torch.tensor(2., requires_grad=True)
b = torch.tensor(1., requires_grad=True)
actual = torch.tensor(10.)

predicted = x*w + b

loss = (predicted - actual)**2

loss.backward()

print("Automatic weight gradient:", w.grad)
print("Automatic bias gradient:", b.grad)

# gradient accumulation

w = torch.tensor(3., requires_grad=True)

loss = w**2
loss.backward()

print("First gradient:", w.grad)

loss = w**2
loss.backward()

print("Second gradient:", w.grad)

w.grad.zero_()
b.grad.zero_()   
# here _ represents in-place functions

loss = w**2
loss.backward()

print("Third gradient:", w.grad)