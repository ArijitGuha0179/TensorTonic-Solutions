import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    y_pred=np.array(y_pred,dtype=float)
    y_true=np.array(y_true,dtype=int)
    row_indices=np.arange(len(y_true))
    prob=y_pred[row_indices,y_true]
    return float(-np.mean(np.log(prob)))