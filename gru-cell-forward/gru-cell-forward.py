import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def gru_cell_forward(x: list, h_prev: list, params: dict) -> np.ndarray:
    """
    Returns the updated hidden state as a NumPy array matching the shape of h_prev.
    """
    x_t = np.array(x, dtype=float)
    h_prev = np.array(h_prev, dtype=float)

    W_z = np.array(params["Wz"], dtype=float)
    U_z = np.array(params["Uz"], dtype=float)
    b_z = np.array(params["bz"], dtype=float)
    W_r = np.array(params["Wr"], dtype=float)
    U_r = np.array(params["Ur"], dtype=float)
    b_r = np.array(params["br"], dtype=float)
    W_h = np.array(params["Wh"], dtype=float)
    U_h = np.array(params["Uh"], dtype=float)
    b_h = np.array(params["bh"], dtype=float)

    z_t = sigmoid(x_t @ W_z + h_prev @ U_z + b_z)
    r_t = sigmoid(x_t @ W_r + h_prev @ U_r + b_r)

    h__t = np.tanh(x_t @ W_h + (r_t * h_prev) @ U_h + b_h)
    h_t = (1 - z_t) * h_prev + z_t * h__t
    return h_t
