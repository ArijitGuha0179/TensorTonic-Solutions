import numpy as np

def knn_distance(X_train: list, X_test: list, k: int) -> np.ndarray:
    """
    Returns a NumPy array with shape (n_test, k).
    """
    # Write code here
    X_train=np.asarray(X_train,dtype=float)
    X_test=np.asarray(X_test,dtype=float)
    if X_test.ndim==1:
        diff=X_test[:,np.newaxis]-X_train[np.newaxis,:]
        distances=np.abs(diff)
        indices=np.argsort(distances,axis=1)[:,:k]
    else:
        diff=X_test[:,np.newaxis,:]-X_train[np.newaxis,:,:]
        distances=np.sqrt(np.sum(diff**2,axis=2))
        indices=np.argsort(distances,axis=1)[:,:k]

    n_train=X_train.shape[0]
    if k>n_train:
        indices=np.pad(indices,pad_width=((0,0,),(0,k-n_train)),mode='constant',constant_values=-1)

    return indices