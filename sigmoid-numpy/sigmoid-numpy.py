import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    x=np.array(x,dtype=float)
    sigmoid_x=1/(1+np.exp(-x))
    return sigmoid_x