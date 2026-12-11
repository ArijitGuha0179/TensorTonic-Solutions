import numpy as np
import math

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    # Write code here
    n=len(x)
    x=np.array(x,dtype=float)
    s=np.sqrt(np.sum((x-np.mean(x))**2)/(n-1))
    s/=math.sqrt(n)
    t=(np.mean(x)-mu0)/s
    return t