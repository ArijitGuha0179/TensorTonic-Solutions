import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    x=np.array(X)
    y=np.array(y)
    z=np.linalg.inv(np.matmul(x.T,x))
    z1=np.matmul(z,x.T)
    return np.matmul(z1,y)
    