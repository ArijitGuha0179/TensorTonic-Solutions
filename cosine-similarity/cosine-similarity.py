import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    a=np.array(a,dtype=float)
    b=np.array(b,dtype=float)
    x=np.dot(a,b)
    a1=np.linalg.norm(a, ord=None, axis=None, keepdims=False)
    b1=np.linalg.norm(b, ord=None, axis=None, keepdims=False)
    if x==0.0:
        return 0.0
    return x/(a1*b1)