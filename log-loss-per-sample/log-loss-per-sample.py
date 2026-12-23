import math

def log_loss(y_true: list, y_pred: list, eps: float = 1e-15) -> list:
    """
    Returns a list of loss values.
    """
    # Write code here
    loss=[]
    for i in range(len(y_pred)):
        p_h=min(1-eps,max(eps,y_pred[i]))
        l=y_true[i]*math.log(p_h)+(1-y_true[i])*math.log(1-p_h)
        loss.append(-1*l)
    
    return loss