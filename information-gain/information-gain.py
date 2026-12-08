import numpy as np

def information_gain(y: list, split_mask: list) -> float:
    """
    Returns the information gain as a float.
    """
    # Write code here
    n=len(y)
    y_l=[]
    y_r=[]
    for i in range(n):
        if split_mask[i]:
            y_l.append(y[i])
        else:
            y_r.append(y[i])
    y=np.array(y,dtype=float)
    y_l=np.array(y_l,dtype=float)
    y_r=np.array(y_r,dtype=float)
    N1=y_l.shape[0]
    N2=y_r.shape[0]
    _,count=np.unique(y,return_counts=True)
    _,count1=np.unique(y_l,return_counts=True)
    _,count2=np.unique(y_r,return_counts=True)
    probs=(count/n)
    probs1=(count1/N1)
    probs2=(count2/N2)
    h1=-np.sum(probs1*np.log2(probs1))
    h2=-np.sum(probs2*np.log2(probs2))
    h=-np.sum(probs*np.log2(probs))
    ig=h-(N1/n)*h1-(N2/n)*h2
    return ig
    