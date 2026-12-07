def scalar_expression_partials(a: float, b: float, c: float, h: float) -> tuple[float, float, float, float]:
    """
    Returns the expression value and numerical partials for a, b, and c.
    """
    def d(a,b,c):
        return a*b+c
    x=d(a,b,c)
    d_a=(d(a+h,b,c)-x)/h
    d_b=(d(a,b+h,c)-x)/h
    d_c=(d(a,b,c+h)-x)/h
    return (x,d_a,d_b,d_c)
