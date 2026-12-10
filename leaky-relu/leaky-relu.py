import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    ans=[]
    for i in x:
        i=float(i)
        if i >0:
            ans.append(i)
        else:
            ans.append(alpha*i)

    return np.array(ans,dtype=float)