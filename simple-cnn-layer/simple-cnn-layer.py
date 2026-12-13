import numpy as np
import torch.nn.functional as F
import torch
def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    # Write code here
    X=torch.tensor(x)
    W=torch.tensor(W)
    b=torch.tensor(b)
    output=F.conv2d(X,W,bias=b,padding=0,stride=1)
    return np.asarray(output,dtype=float)