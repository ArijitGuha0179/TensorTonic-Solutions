def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here
    x=np.array(X,dtype=float)
    w=np.array(W,dtype=float)

    b=np.array(b,dtype=float)
    y=x @ w +b
    return list(y)