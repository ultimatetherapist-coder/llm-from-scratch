import torch.nn.functional as F
import torch
import torch.nn as nn

actual_tensor = torch.tensor([2., 4., 6., 8.])
predicted_tensor = torch.tensor([3., 5., 4., 7.])

def mse_torch(actual, predicted):
    error = torch.sub(actual,predicted)**2
    return(torch.mean(error))
    

loss = mse_torch(actual_tensor, predicted_tensor)
print("PyTorch MSE Loss:", loss)

loss = F.mse_loss(predicted_tensor , actual_tensor)
print("Built in mse loss:", loss)

criterion = nn.MSELoss()
loss = criterion(predicted_tensor , actual_tensor)
print("Build in nn func:",loss)