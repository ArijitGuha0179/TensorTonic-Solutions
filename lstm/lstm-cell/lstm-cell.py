import torch

def lstm_cell(x_t: torch.Tensor, h_prev: torch.Tensor, C_prev: torch.Tensor,
              W_f: torch.Tensor, W_i: torch.Tensor, W_c: torch.Tensor, W_o: torch.Tensor,
              b_f: torch.Tensor, b_i: torch.Tensor, b_c: torch.Tensor, b_o: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_state and cell_state, both with the shape of h_prev and the dtype of x_t.
    """
    f_t=torch.sigmoid(torch.cat([h_prev,x_t],dim=-1)@W_f.T+b_f)
    i_t=torch.sigmoid(torch.cat([h_prev,x_t],dim=-1)@W_i.T+b_i)
    c__t=torch.tanh(torch.cat([h_prev,x_t],dim=-1)@W_c.T+b_c)
    c_t=f_t*C_prev+i_t*c__t
    o_t=torch.sigmoid(torch.cat([h_prev,x_t],dim=-1)@W_o.T+b_o)
    h_t=o_t*torch.tanh(c_t)
    return {"hidden_state": h_t, "cell_state": c_t}
    
