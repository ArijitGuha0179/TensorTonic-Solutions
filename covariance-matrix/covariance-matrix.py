import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here
    X=np.array(X,dtype=float)
    N,D=X.shape
    X_c=X-np.mean(X,axis=0)
    sum=X_c.T @ X_c
    sum/=(N-1)
    return sum