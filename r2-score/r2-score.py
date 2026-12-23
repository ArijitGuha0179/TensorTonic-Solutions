import numpy as np

def r2_score(y_true: list, y_pred: list) -> float:
    """
    Returns the coefficient of determination as a Python float.
    """
    # Write code here
    y=np.array(y_true,dtype=float)
    y_h=np.array(y_pred,dtype=float)
    num=np.sum(np.square(y-y_h))
    deno=np.sum(np.square(y-np.mean(y)))
    if deno==0:
        return 1.0 if num==0 else 0.0
    return 1-(num/deno)