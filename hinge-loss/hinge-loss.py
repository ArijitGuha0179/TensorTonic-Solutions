import numpy as np

def hinge_loss(y_true: list, y_score: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    n=len(y_true)
    y_i=np.array(y_true,dtype=float)
    s_i=np.array(y_score,dtype=float)
    z=y_i * s_i
    m=np.full(n,margin)
    ze=np.zeros(n)
    if reduction=="mean":
        return np.mean(np.maximum(ze,m-z))
    else:
        return np.sum(np.maximum(ze,m-z))
        