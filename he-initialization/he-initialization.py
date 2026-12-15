import math

def he_initialization(W: list, fan_in: int) -> list:
    """
    Returns the weights mapped to the He uniform range.
    """
    # Write code here
    l=math.sqrt(6/fan_in)
    for i in range(len(W)):
        for j in range(len(W[i])):
            W[i][j]=W[i][j]*2.0*l-l

    return W