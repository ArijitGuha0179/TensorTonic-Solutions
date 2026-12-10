import numpy as np

def tanh(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x=np.array(x,dtype=float)
    a=np.exp(x)-np.exp(-x)
    b=np.exp(x)+np.exp(-x)
    tanh_x=a/b
    return tanh_x