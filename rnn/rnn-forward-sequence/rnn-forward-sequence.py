import torch

def rnn_forward(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, b_h: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_states of shape (N, T, H) and final_hidden_state of shape (N, H), both with the dtype of X.
    """
    h_t=h_0
    ans=[]
    for i in range(X.shape[1]):
        a=X[:,i,:]@W_xh.T+h_t@W_hh.T+b_h
        h_t=torch.tanh(a)
        ans.append(h_t)
        
    return  {"hidden_states": 
             torch.stack(ans,dim=1), "final_hidden_state": h_t}