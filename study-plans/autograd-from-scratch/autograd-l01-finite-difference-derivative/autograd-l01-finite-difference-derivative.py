import numpy as np

def finite_difference_derivative(coefficients: list, x: float, h: float) -> tuple[float, float, float]:
    """
    Returns the value at x, the value at x plus h, and the estimated slope.
    """
    f_x=0
    f_x_h=0
    n=len(coefficients)
    for i in range(n):
        f_x+=coefficients[n-i-1]*(x**(n-i-1))
        f_x_h+=coefficients[n-i-1]*((x+h)**(n-i-1))
    slope=(f_x_h-f_x)/h
    return (f_x,f_x_h,slope)
