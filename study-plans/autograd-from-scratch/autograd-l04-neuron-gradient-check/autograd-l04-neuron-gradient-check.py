import torch

def neuron_gradient_check(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, h: float) -> tuple:
    """
    Returns five tensors: analytic/numerical weight gradients, analytic/numerical bias gradients, maximum error.
    """
    inputs=inputs.to(torch.float64)
    weights=weights.to(torch.float64)
    bias=bias.to(torch.float64)
    a=torch.sum(inputs*weights)+bias
    y=torch.tanh(a)
    def L(x,w,b):
        return torch.tanh(torch.sum(x*w)+b)
    d_y_a=1-y**2
    d_y_w=d_y_a*inputs
    d_y_b=d_y_a
    L_y_w=torch.empty_like(weights)
    for index in range(weights.numel()):
        per_weights=weights.clone()
        per_weights[index]+=h
        per_output=torch.tanh(torch.sum(inputs*per_weights)+bias)
        L_y_w[index]=(per_output-y)/h
    L_y_b=(L(inputs,weights,bias+h)-y)/h
    if weights.numel()==0:
        err=torch.abs(L_y_b-d_y_b)
    else:
        err_w=torch.max(torch.abs(L_y_w-d_y_w))
        err_b=torch.max(torch.abs(L_y_b-d_y_b))
        err=torch.maximum(err_w,err_b)
    return (d_y_w,L_y_w,d_y_b,L_y_b,err)
    
    
