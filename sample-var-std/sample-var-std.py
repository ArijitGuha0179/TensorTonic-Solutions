import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    n=len(x)
    x=np.array(x,dtype=float)
    mean=np.mean(x)
    s=np.sum((x-mean)**2)
    s=s/(n-1)
    return {"variance":s,"standard_deviation":np.sqrt(s)}
    
    