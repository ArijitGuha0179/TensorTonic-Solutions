import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    # Write code here
    matrix=np.asarray(matrix,dtype=float)
    eigenvalues,eigenvectors=np.linalg.eig(matrix)
    return sorted(eigenvalues)