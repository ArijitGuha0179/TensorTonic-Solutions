import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    # Write code here
    X=np.asarray(X,dtype=float)
    Y=np.asarray(y,dtype=float)
    A=X.T @ X
    n,m=A.shape
    B=lam*np.identity(n)
    W1=np.linalg.inv(A+B)@ X.T
    W=W1 @ Y
    return W
    
    