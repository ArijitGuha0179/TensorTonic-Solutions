import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """
    Returns the area as a float.
    """
    # Write code here
    sum=0
    for i in range(len(fpr)-1):
        temp=(tpr[i+1]+tpr[i])/2
        sum+=((fpr[i+1]-fpr[i])*temp)
    return sum