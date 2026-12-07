import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    y=np.asarray(y,dtype=float)
    _,counts=np.unique(y,return_counts=True)
    probs=counts/len(y)
    probs=probs[probs>0]
    
    entropy=np.sum(probs*np.log2(probs))
    return -1.0 * float(entropy)