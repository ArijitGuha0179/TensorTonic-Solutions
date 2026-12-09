def value_multiplication_node(left: dict, right: dict, output_id: str) -> dict:
    """
    Returns the node dictionary with id, data, grad, op, and parents.
    """
    sum=left["data"]*right["data"]
    output={"id":output_id,"data":sum,"grad":0.0,"op":"*","parents":[left,right]}
    return output
