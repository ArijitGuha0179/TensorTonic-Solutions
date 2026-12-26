import math
import numpy as np

def perplexity(prob_distributions: list, actual_tokens: list) -> float:
    """
    Returns the sequence perplexity.
    """
    # Write code here
    p=[]
    for i,x in enumerate(actual_tokens):
        p.append(prob_distributions[i][x])
    n=len(p)
    p=np.array(p,dtype=float)
    H=np.sum(np.log(p))/n
    return math.exp(-H)
    