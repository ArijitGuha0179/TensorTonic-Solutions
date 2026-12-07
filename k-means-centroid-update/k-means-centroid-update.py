from collections import defaultdict
import numpy as np
def k_means_centroid_update(points: list, assignments: list, k: int) -> list:
    """
    Returns one updated centroid for each cluster.
    """
    # Write code here
    h=defaultdict(list)
    for i in range(len(assignments)):
        h[assignments[i]].append(points[i])

    ans=[]
    n=len(points[0]) if points else 0
    for centroid_id in range(k):
        if centroid_id in h:
            mat=np.asarray(h[centroid_id],dtype=float)
            temp=np.mean(mat,axis=0)
            temp=list(temp)  
            ans.append(temp)
        else:
            ans.append([0.0]*n)
            

    return ans