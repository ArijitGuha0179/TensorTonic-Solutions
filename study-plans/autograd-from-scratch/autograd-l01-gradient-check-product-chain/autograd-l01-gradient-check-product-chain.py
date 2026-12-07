import numpy as np

def gradient_check_product_chain(
    a: float,
    b: float,
    c: float,
    f: float,
    h: float,
) -> tuple[float, list, list, float]:
    """
    Returns loss, analytic gradients, numerical gradients, and maximum error.
    """
    def loss(a,b,c,f):
        return (a*b+c)*f
    x=loss(a,b,c,f)
    L_a=(loss(a+h,b,c,f)-x)/h
    L_b=(loss(a,b+h,c,f)-x)/h
    L_c=(loss(a,b,c+h,f)-x)/h
    L_f=(loss(a,b,c,f+h)-x)/h

    G_a=f*b
    G_b=f*a
    G_c=f
    G_f=a*b+c
    analytic=[G_a,G_b,G_c,G_f]
    numerical=[L_a,L_b,L_c,L_f]
    max_error = float(np.max(np.abs(np.asarray(analytic) - np.asarray(numerical))))
    return (x,analytic,numerical,max_error)
    
