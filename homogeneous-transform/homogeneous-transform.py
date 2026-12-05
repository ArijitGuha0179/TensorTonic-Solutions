import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    
    p=np.array(points,dtype=float)
    print(p.ndim)
    if p.ndim==1:
        p=np.pad(p,pad_width=(0,1),constant_values=1.0)
    else:
        p=np.pad(p,pad_width=((0,0),(0,1)),constant_values=1.0)
    T=np.array(T,dtype=float)
    p_h=np.matmul(T,p.T)
    return p_h[:-1].T