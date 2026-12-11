import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Write code here
    X=np.array(X,dtype=float)
    covar=np.cov(X,rowvar=False)

    std_devs=np.sqrt(np.diag(covar)) # sqrt of sum of diagonals
    deno=np.outer(std_devs,std_devs)
    return (covar/deno)