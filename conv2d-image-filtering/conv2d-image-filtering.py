import torch
import torch.nn.functional as F

def conv2d(image: list, kernel: list, stride: int = 1, padding: int = 0) -> list:
    """
    Returns a two-dimensional list.
    """
    # 1. Convert to float tensors (required by F.conv2d)
    X = torch.tensor(image, dtype=torch.float32)
    W = torch.tensor(kernel, dtype=torch.float32)
    
    # 2. Reshape 2D inputs (H, W) into 4D (Batch, Channels, H, W)
    X = X.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, H_in, W_in)
    W = W.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, kH, kW)
    
    # 3. Pass the dynamic stride and padding variables
    output = F.conv2d(X, W, stride=stride, padding=padding)
    
    # 4. Remove the extra dimensions and convert back to a standard 2D Python list
    return output.squeeze(0).squeeze(0).tolist()
