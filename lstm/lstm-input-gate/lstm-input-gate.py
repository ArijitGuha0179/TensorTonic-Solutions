import torch

def input_gate(h_prev: torch.Tensor, x_t: torch.Tensor,
               W_i: torch.Tensor, b_i: torch.Tensor,
               W_c: torch.Tensor, b_c: torch.Tensor) -> dict:
    """
    Returns a dictionary with input_gate and candidate_state, each with the shape and dtype of h_prev.
    """
    ip=torch.sigmoid(torch.cat([h_prev,x_t],dim=-1)@W_i.T+b_i)
    C_t=torch.tanh(torch.cat([h_prev,x_t],dim=-1)@W_c.T+b_c)
    return {"input_gate": ip, "candidate_state": C_t}