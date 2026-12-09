import torch

def scalar_neuron_module(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns a scalar tensor preserving the input dtype and device.
    """
    if nonlinear:
        a=torch.sum(inputs*weights)+bias
        return torch.tanh(a)
    else:
        return torch.sum(inputs*weights)+bias
