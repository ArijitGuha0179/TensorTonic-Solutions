import numpy as np

def rnn_step_forward(x_t: list, h_prev: list, Wx: list, Wh: list, b: list) -> np.ndarray:
    """
    Returns a NumPy array with shape (H,).
    """
    # Write code here
    x_t=np.array(x_t,dtype=float)
    h_prev=np.array(h_prev,dtype=float)
    Wx=np.array(Wx,dtype=float)
    Wh=np.array(Wh,dtype=float)
    b=np.array(b,dtype=float)
    a=x_t@Wx+h_prev@Wh+b
    return np.tanh(a)