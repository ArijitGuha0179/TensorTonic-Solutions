def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float. Rounding to four decimals is optional.
    """
    # Write code here
    tp=0
    for i in range(len(y_pred)):
        if y_pred[i]==y_true[i]:
            tp+=1

    err=len(y_true)-tp
    deno=2*tp+2*err
    return round(2*tp/deno,4)