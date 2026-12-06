import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    new_vales=[]
    n=len(values)
    for i in range(n):
        val=values[i]-learning_rate*gradients[i]
        new_vales.append(val)

    L_pred=sum(gradients[i]*(new_vales[i]-values[i]) for i in range(n))
    return (new_vales,L_pred)
