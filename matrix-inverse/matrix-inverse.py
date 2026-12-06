import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    # Write code here
    A=np.asarray(A,dtype=float)
    det=np.linalg.det(A)
    if det!=0:
        return np.linalg.inv(A)
    else:
        return None