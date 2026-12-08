import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    # Write code here
    n=len(y_pred)
    y_pred=np.array(y_pred,dtype=float)
    y_true=np.array(y_true,dtype=float)
    mse=np.sum((y_pred-y_true)**2)/n
    return mse