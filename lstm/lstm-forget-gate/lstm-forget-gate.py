import torch

def forget_gate(h_prev: torch.Tensor, x_t: torch.Tensor,
                W_f: torch.Tensor, b_f: torch.Tensor) -> torch.Tensor:
    """
    Returns the forget-gate values with the shape and dtype of h_prev.
    """
    a=torch.cat([h_prev,x_t],dim=-1) @ W_f.T+b_f
    return torch.sigmoid(a)