
import torch
def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    """
    Returns the maximum value from every pooling window.
    """
    # Write code here
    
    x=torch.tensor(X,dtype=float)
    max_pool=torch.nn.MaxPool2d(pool_size,stride)
    if x.ndim==2:
        x=x.unsqueeze(0)
        out=max_pool(x)
        out=out.squeeze(0)
    else:
        out=max_pool(x)
    return out.tolist()
    
    