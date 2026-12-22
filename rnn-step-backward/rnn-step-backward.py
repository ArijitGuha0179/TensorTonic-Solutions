import numpy as np
import torch

def rnn_step_backward(dh: list, cache: list) -> dict:
    """
    Returns a dictionary with dx_t, dh_prev, dW, dU, and db.
    """
    # Write code here
    d_h = np.asarray(dh, dtype=float)
    x_t,h_prev,h_t,W,U,b=cache
    x_t=np.asarray(x_t, dtype=float)
    h_prev=np.asarray(h_prev, dtype=float)
    h_t=np.asarray(h_t, dtype=float)
    W=np.asarray(W, dtype=float)
    U=np.asarray(U, dtype=float)
    b=np.asarray(b, dtype=float)
    d_z=d_h*(1-h_t**2)
    d_x=W.T@d_z
    dh_prev=U.T@ d_z
    if d_z.ndim==1:
        dW=np.outer(d_z,x_t)
        dU=np.outer(d_z,h_prev)
        db=d_z.copy()
    else:
        dW=d_z@x_t.T
        dU=d_z@h_prev.T
        db=np.sum(d_z, axis=-1)
    return  {"dx_t": d_x, "dh_prev":dh_prev, "dW":dW, "dU":dU, "db": db}