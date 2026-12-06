import numpy as np

def rotate_around_z(points: list, theta: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as points.
    """
    # Write code here
    p=np.asarray(points,dtype=float)
    if p.ndim==1:
        x=p[0]*np.cos(theta)-p[1]*np.sin(theta)
        y=p[0]*np.sin(theta)+p[1]*np.cos(theta)
        z=p[2]
        return np.array([x,y,z])
    else:
        
        for i in range(len(p)):
            x=p[i,0]
            y=p[i,1]
            p[i,0]=x*np.cos(theta)-y*np.sin(theta)
            p[i,1]=x*np.sin(theta)+y*np.cos(theta)
            p[i,2]=p[i,2]
            
        return p
        