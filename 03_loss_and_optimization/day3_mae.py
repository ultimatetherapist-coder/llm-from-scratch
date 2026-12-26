import torch

actual_tensor = torch.tensor([2., 4., 6., 8.])
predicted_tensor = torch.tensor([3., 5., 4., 7.])

def mae_torch(actual, predicted):
    error = torch.sub(actual,predicted)
    abs_error = torch.abs(error)
    return(torch.mean(abs_error))


loss = mae_torch(actual_tensor, predicted_tensor)
print("PyTorch MAE Loss:", loss)

import torch.nn.functional as F

loss = F.l1_loss(predicted_tensor, actual_tensor)
print("Functional MAE Loss:", loss)

import torch.nn as nn

criterion = nn.L1Loss()
loss = criterion(predicted_tensor , actual_tensor)
print("NN func as mae loss:", loss)