import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    """
    Returns the impurity as a float.
    """
    # Write code here
    y_l=np.array(y_left,dtype=float)
    y_r=np.array(y_right,dtype=float)
    N1=y_l.shape[0]
    N2=y_r.shape[0]
    if N1==0 and N2==0:
        return 0
    _,count1=np.unique(y_l,return_counts=True)
    _,count2=np.unique(y_r,return_counts=True)
    probs1=(count1/N1)
    probs2=(count2/N2)
    g1=1-np.sum(probs1**2)
    g2=1-np.sum(probs2**2)
    gsplit=(N1*g1+N2*g2)/(N1+N2)
    return gsplit