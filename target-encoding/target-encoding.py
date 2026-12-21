import numpy as np
def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    # Write code here
    if not categories:
        return []
    categories=np.array(categories)
    targets=np.array(targets,dtype=np.float64)
    _,inverse=np.unique(categories,return_inverse=True)
    counts=np.bincount(inverse)
    sum=np.bincount(inverse,weights=targets)
    means=sum/counts
    return means[inverse].tolist()