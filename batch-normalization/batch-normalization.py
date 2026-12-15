import numpy as np

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x = np.array(x, dtype=float)
    gamma = np.array(gamma, dtype=float)
    beta = np.array(beta, dtype=float)

    # Reduce over batch (0) and any spatial dims (2, 3, ...), preserving channel axis (1)
    reduce_axes = (0,) + tuple(range(2, x.ndim))
    mean = np.mean(x, axis=reduce_axes, keepdims=True)
    var = np.var(x, axis=reduce_axes, keepdims=True)

    x_hat = (x - mean) / np.sqrt(var + eps)

    param_shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
    gamma = gamma.reshape(param_shape)
    beta = beta.reshape(param_shape)

    return gamma * x_hat + beta