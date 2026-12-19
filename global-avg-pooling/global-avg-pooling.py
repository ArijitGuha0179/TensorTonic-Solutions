import numpy as np
import torch.nn.functional as F
import torch

def global_avg_pool(x: list) -> np.ndarray:
    """
    Returns a spatially averaged NumPy array with shape (C,) or (N, C).
    """
    # Write code here
    x=torch.tensor(x,dtype=float)
    if x.ndim==2:
        x=x.unsqueeze(0)
        out=F.adaptive_avg_pool2d(x,(1,1)).squeeze((-2, -1))
        out=out.squeeze(0).tolist()
        return np.array(out,dtype=float)
    else:
        out=F.adaptive_avg_pool2d(x,(1,1)).squeeze((-2, -1))
        return np.array(out.tolist(),dtype=float)
    