import numpy as np


def gini_impurity(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / y.size
    return float(1.0 - np.sum(probs ** 2))


def decision_tree_split(X: list, y: list) -> list:
    """
    Returns the best feature index and threshold.
    """
    # Write code here
    best_gain=-1.0
    best_thres=None
    best_feat=None

    X=np.array(X,dtype=float)
    y=np.array(y,dtype=float)
    parent_gini=gini_impurity(y)
    n_samples,n_feat=X.shape
    for feat_idx in range(n_feat):
        col=X[:,feat_idx]
        unique_cols=np.unique(col)
        if unique_cols.size<2:
            continue

        thesholds=(unique_cols[:-1]+unique_cols[1:])/2.0

        for thresh in thesholds:
            left_mask=col<=thresh
            right_mask=~left_mask
            n_left = np.sum(left_mask)
            n_right = n_samples - n_left
            if n_left == 0 or n_right == 0:
                continue

            weighted_gini = (
                (n_left / n_samples) * gini_impurity(y[left_mask])
                + (n_right / n_samples) * gini_impurity(y[right_mask])
            )
            gain = parent_gini - weighted_gini
            if gain>best_gain:
                best_gain = gain
                best_feat = int(feat_idx)
                best_thresh = float(thresh)

    return [best_feat, best_thresh]
    
        